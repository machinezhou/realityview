"""Post-seal synchronized CARLA review, including the difficult cold start."""
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from collect24 import digest, guard, read, write
from diagnostics.occlusion29_review import encoder
from diagnostics.trail30 import CLIP, archive
from diagnostics.trail30_review import join, panel
from diagnostics.trail30_score import load_frame
from rebuild.codec import decode_rgb
from style28 import probe
from style28_review import lamp


def layout(arrays,t):
    gt,raw,old,new = map(Image.fromarray,arrays)
    labels = ["CARLA  ·  参考","2.10  ·  上一版","2.11"]
    def local(box):
        return panel([im.crop(box) for im in (gt,old,new)],labels,t)
    full = join(panel([gt,raw],["CARLA  ·  参考","原始 M"],t),
                panel([old,new],["2.10  ·  上一版","2.11  ·  几何核验"],t))
    edges = join(local((240,104,664,328)),local((856,270,1280,494)))
    sides = join(local((180,32,780,532)),local((680,228,1280,720)))
    return dict(M=new,compare=full,detail=edges,sides=sides)


def review(out,previous,final):
    guard(1_000_000_000)
    cv2.setNumThreads(1)
    left,right = [read(p/"audit.json") for p in (previous,final)]
    assert all(left[k]==right[k] for k in ("weights","spec","sources"))
    spec = right["spec"]
    assert spec["name"]==CLIP
    src,dst = Path(spec["src"]),Path(spec["dst"])
    assert digest(dst/"supervision.json")==spec["labels"]
    labels = read(dst/"supervision.json")
    videos,red = {},[]
    try:
        for t in range(100):
            assert left["frames"][t]["ns"]==right["frames"][t]["ns"]==spec["times"][t][1]
            gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
            arrays = [gt,archive(t,0),load_frame(previous,"contact",t,left),load_frame(final,"volume",t,right)]
            red.append([float(lamp(a)[0]) for a in arrays])
            for key,im in layout(arrays,t).items():
                if t==0:
                    videos[key] = encoder(out/(key+".mp4"),im.size)
                videos[key].stdin.write(im.tobytes())
                if t in (0,49,85,86):
                    im.save(out/f"{key}-{t:03}.png")
    finally:
        for handle in videos.values():
            handle.stdin.close()
        assert all(code==0 for code in [handle.wait() for handle in videos.values()])
    results = {}
    for name in videos:
        path = out/(name+".mp4")
        info = probe(path,Image.open(out/f"{name}-085.png").size)
        info["mae"] = {}
        cap = cv2.VideoCapture(str(path))
        for t in range(100):
            ok,a = cap.read()
            assert ok
            if t in (0,49,85,86):
                ref = cv2.imread(str(out/f"{name}-{t:03}.png"))
                value = float(cv2.absdiff(a,ref).mean())
                assert value<5
                info["mae"][str(t)] = value
        assert not cap.read()[0]
        cap.release()
        results[name] = info
    brake = [r["optical"]["actors"][0]["state"][0] for r in labels]
    on,off = [np.array([v for v,b in zip(red,brake) if b is k]) for k in (True,False)]
    assert len(on)==20 and len(off)==78
    write(out/"review.json",dict(source=digest(Path(__file__)),versions=[digest(p/"audit.json") for p in (previous,final)],
          red_delta=(on.mean(0)-off.mean(0)).tolist(),videos=results))


if __name__=="__main__":
    review(*map(Path,sys.argv[1:]))
