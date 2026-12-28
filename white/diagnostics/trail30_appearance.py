"""Post-replay. Quantify the blue tint and near-car dark road separately from RGB."""
from pathlib import Path
import sys

import cv2
import numpy as np

from collect24 import digest, read, write
from diagnostics.trail30 import CLIP, archive
from diagnostics.trail30_score import load_frame
from rebuild.codec import decode_rgb


def blue(im):
    r,g,b = cv2.split(im.astype("f4"))
    return b-(r+g)/2


def measure(out,earlier,final):
    cv2.setNumThreads(1)
    trial,chosen = [read(p/"audit.json") for p in (earlier,final)]
    spec = chosen["spec"]
    assert spec==trial["spec"] and spec["name"]==CLIP
    src,dst = Path(spec["src"]),Path(spec["dst"])
    assert digest(dst/"supervision.json")==spec["labels"]
    labels = read(dst/"supervision.json")
    box = np.s_[175:225,455:550]
    yy,xx = np.ogrid[:720,:1280]
    rows = []
    for t in range(100):
        gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
        path = dst/f"{t:03}.npz"
        assert digest(path)==labels[t]["mask"]
        with np.load(path) as data:
            sem = data["semantic"]
        path = final/f"{t:03}.npy"
        assert digest(path)==chosen["frames"][t]["stats"]
        candidate,age,weight,risk,used = np.load(path)
        images = [archive(t,0),archive(t,1),load_frame(earlier,"bearing",t,trial),
                  load_frame(final,"contact",t,chosen)]
        # Dark road is a proxy, not a GT shadow mask. Select only by the reference.
        road = (sem==1)&(xx>=760)&(xx<1050)&(yy>=520)
        intensity = gt.sum(2)
        dark = road&(intensity<.7*np.median(intensity[road]))
        assert dark.any()
        target = blue(gt[box])
        tint = [blue(im[box])-target for im in images]
        fields = dict(wall=(xx>=1050)&(sem==4),
                      trail=(xx>=920)&(xx<1060)&(yy>=410)&(yy<504)&(sem==1),
                      shot=(xx>=455)&(xx<550)&(yy>=175)&(yy<225))
        row = dict(t=t,dark=[int(dark.sum()),*[int(np.abs(im[dark].astype("i2")-gt[dark]).sum()) for im in images]],
                   blue_bias=[float(a.mean()) for a in tint],blue_error=[float(abs(a).mean()) for a in tint])
        for key,mask in fields.items():
            region = mask[4::8,4::8]
            row[key] = [int(region.sum()),*[float(a[region].sum(dtype="f8"))
                        for a in (candidate,age>0,weight,risk,used)]]
        rows.append(row)
    totals = {key:np.sum([row[key] for row in rows],axis=0).tolist() for key in rows[0] if key!="t"}
    print(totals,rows[85])
    write(out/"appearance.json",dict(source=digest(Path(__file__)),earlier=digest(earlier/"audit.json"),
          final=digest(final/"audit.json"),keys=["raw","base","bearing","contact"],totals=totals,rows=rows))


if __name__=="__main__":
    measure(*map(Path,sys.argv[1:]))
