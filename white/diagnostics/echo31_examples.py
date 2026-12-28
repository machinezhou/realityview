"""Post-seal review of the reported tint and the largest development regression."""
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from collect24 import digest, guard, read, write
from diagnostics.occlusion29_review import encoder
from diagnostics.trail30 import ARCHIVE, CLIP, archive
from diagnostics.trail30_appearance import blue
from diagnostics.trail30_review import panel, join
from diagnostics.trail30_score import load_frame
from rebuild.codec import decode_rgb
from style28 import probe


def export(out,paths):
    cv2.setNumThreads(1)
    guard(500_000_000)
    old,new = [read(p/"audit.json") for p in paths]
    spec = old["spec"]
    assert spec==new["spec"] and old["weights"]==new["weights"]
    fixed = spec["name"]==CLIP
    if fixed:
        assert read(ARCHIVE/"result.json")["inputs"]==spec["input_sha"]
    else:
        assert spec["split"]=="dev"
    src,dst = Path(spec["src"]),Path(spec["dst"])
    assert digest(dst/"supervision.json")==spec["labels"]
    labels = read(dst/"supervision.json")
    name = "versions" if fixed else "regression"
    path = out/(name+".mp4")
    titles = ["CARLA","原始 M","2.9","2.10","2.11"] if fixed else ["CARLA","2.10","2.11"]
    boxes = [(260,60,684,492),(856,280,1280,712)] if fixed else [(0,0,600,524)]
    rows = []
    handle = None
    try:
        for t in range(100):
            assert old["frames"][t]["ns"]==new["frames"][t]["ns"]==spec["times"][t][1]
            gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
            arr = [gt]
            if fixed:
                arr += [archive(t,0),archive(t,1)]
            arr += [load_frame(paths[0],"contact",t,old),load_frame(paths[1],"volume",t,new)]
            if fixed:
                window = [blue(im[175:225,455:550]) for im in arr]
                rows.append([float(abs(a-window[0]).mean()) for a in window[1:]])
            panels = [panel([Image.fromarray(a).crop(box) for a in arr],titles,t) for box in boxes]
            image = join(*panels) if fixed else panels[0]
            if handle is None:
                handle = encoder(path,image.size)
            handle.stdin.write(image.tobytes())
            if t in (25,85):
                image.save(out/f"{name}-{t:03}.png")
    finally:
        if handle is not None:
            handle.stdin.close()
            assert handle.wait()==0
    info = probe(path,image.size)
    cap = cv2.VideoCapture(str(path))
    for t in range(100):
        ok,im = cap.read()
        assert ok
        if t in (25,85):
            assert cv2.absdiff(im,cv2.imread(str(out/f"{name}-{t:03}.png"))).mean()<5
    assert not cap.read()[0]
    cap.release()
    return dict(clip=spec["name"],sha=info["sha256"],columns=titles,tint=rows,
                audits=[digest(p/"audit.json") for p in paths])


if __name__=="__main__":
    out,old,new,bad = map(Path,sys.argv[1:])
    write(out/"examples.json",dict(source=digest(Path(__file__)),
          versions=export(out,[old,new]),regression=export(out,[bad,bad])))
