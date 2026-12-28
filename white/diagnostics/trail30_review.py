"""Synchronized CARLA review exports from sealed PNG only. Headers outside the pixels."""
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from collect24 import digest, guard, read, write
from diagnostics.occlusion29_review import clock, encoder, header
from diagnostics.trail30 import ARCHIVE, CLIP, archive
from diagnostics.trail30_score import load_frame
from rebuild.codec import decode_rgb
from style28 import probe
from style28_review import lamp


def panel(images,labels,t):
    w,h = images[0].size
    canvas = header(labels,w,h)
    for j,im in enumerate(images):
        canvas.paste(im,(j*w,60))
    clock(canvas,t)
    return canvas


def join(a,b):
    whole = Image.new("RGB",(a.width,a.height+b.height))
    whole.paste(a)
    whole.paste(b,(0,a.height))
    return whole


def compose(images,t):
    gt,raw,old,new = images
    whole = join(panel([gt,raw],["CARLA  ·  参考","原始 M"],t),
                 panel([old,new],["2.9  ·  遮挡版","2.10  ·  拖影修正"],t))
    labels = ["CARLA  ·  参考","2.9  ·  遮挡版","2.10  ·  修正"]
    def local(box):
        return panel([im.crop(box) for im in (gt,old,new)],labels,t)
    left = local((180,32,780,532))
    right = local((680,228,1280,720))
    target = local((305,43,713,489))
    return dict(M=new,compare=whole,sides=join(left,right),focus=target)


def review(out,root):
    guard(1_000_000_000)
    cv2.setNumThreads(1)
    receipt = read(root/"audit.json")
    spec = receipt["spec"]
    assert spec["name"]==CLIP
    variant = next(k for k in ("contact","bearing") if k in receipt["frames"][0]["png"])
    src,dst = Path(spec["src"]),Path(spec["dst"])
    assert digest(dst/"supervision.json")==spec["labels"]
    assert read(ARCHIVE/"result.json")["inputs"]==spec["input_sha"]
    labels = read(dst/"supervision.json")
    videos,frames,red = {},[],[]
    try:
        for t in range(100):
            assert receipt["frames"][t]["ns"]==spec["times"][t][1]
            gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
            arrays = [gt,archive(t,0),archive(t,1),load_frame(root,variant,t,receipt)]
            red.append([float(lamp(a)[0]) for a in arrays])
            images = compose([Image.fromarray(a) for a in arrays],t)
            for key,im in images.items():
                if not t:
                    videos[key] = encoder(out/(key+".mp4"),im.size)
                videos[key].stdin.write(im.tobytes())
                if t==85:
                    im.save(out/(key+".png"))
            frames.append(dict(t=t,ns=spec["times"][t][1],red=red[-1]))
    finally:
        for handle in videos.values():
            handle.stdin.close()
        codes = [v.wait() for v in videos.values()]
        if any(codes):
            raise RuntimeError(codes)
    reports = {}
    for key in videos:
        path = out/(key+".mp4")
        reference = Image.open(out/(key+".png"))
        info = probe(path,reference.size)
        cap = cv2.VideoCapture(str(path))
        ok = True
        for t in range(100):
            ok,decoded = cap.read()
            if not ok:
                raise ValueError((path,t))
            if t==85:
                info["mae85"] = float(cv2.absdiff(decoded[:,:,::-1],np.array(reference)).mean())
                assert info["mae85"]<5
        assert not cap.read()[0]
        cap.release()
        reports[key] = info
    brake = [r["optical"]["actors"][0]["state"][0] for r in labels]
    on,off = [np.array([v for v,b in zip(red,brake) if b is k]) for k in (True,False)]
    assert len(on)==20 and len(off)==78
    write(out/"review.json",dict(source=digest(Path(__file__)),audit=digest(root/"audit.json"),variant=variant,
          frames=frames,red_delta=(on.mean(0)-off.mean(0)).tolist(),videos=reports))


if __name__=="__main__":
    review(*map(Path,sys.argv[1:]))
