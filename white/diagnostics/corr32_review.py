"""Native fixed sequence and regression review. Sealed PNGs only, titles outside the image."""
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from collect24 import digest,guard,read,write
from diagnostics.corr32_score import baseline
from diagnostics.occlusion29_review import encoder
from diagnostics.trail30 import CLIP,archive
from diagnostics.trail30_review import join,panel
from diagnostics.trail30_score import load_frame
from rebuild.codec import decode_rgb
from style28 import probe
from style28_review import lamp


def layout(images,t,fixed):
    gt,contact,volume,motion,verified,boundary = map(Image.fromarray,images)
    def cropped(group,labels,box):
        return panel([im.crop(box) for im in group],labels,t)
    if not fixed:
        four = [gt,contact,volume,boundary]
        tags = ["CARLA","2.10","2.11","2.12"]
        return dict(windows=cropped(four,tags,(0,40,480,376)),
                    regression=join(panel(four[:2],tags[:2],t),panel(four[2:],tags[2:],t)))
    raw = Image.fromarray(archive(t,0))
    previous = Image.fromarray(archive(t,1))
    full = join(panel([gt,raw,previous],["CARLA  ·  参考","原始 M","2.9  ·  首表面"],t),
                panel([contact,volume,boundary],["2.10  ·  回采","2.11  ·  外接框","2.12  ·  跨帧核验与特征隔离"],t))
    def detail(box):
        return cropped([gt,volume,motion,verified,boundary],
                       ["CARLA","2.11","仅运动核验","加观测选择","2.12"],box)
    def side(box):
        return cropped([gt,volume,verified,boundary],["CARLA","2.11","仅几何与观测修正","2.12"],box)
    return dict(M=boundary,verified=verified,compare=full,
                detail=join(detail((298,65,682,305)),detail((896,267,1280,507))),
                sides=join(side((202,47,762,537)),side((720,228,1280,718))))


def review(out,base,final):
    guard(1_000_000_000)
    cv2.setNumThreads(1)
    main = read(final/"audit.json")
    assert digest(base/"audit.json")==main["base"]
    spec = main["spec"]
    fixed = spec["name"]==CLIP
    a,b,_ = baseline(spec)
    paths = [(a,"contact"),(b,"volume"),(base,"motion"),(final,"verified"),(final,"boundary")]
    records = [(p,k,read(p/"audit.json")) for p,k in paths]
    for p,_,rec in records:
        assert read(p/"execution.json")["exit_code"]==0
        assert all(rec[k]==main[k] for k in ("weights","spec","sources","config","seed"))
    src,dst = Path(spec["src"]),Path(spec["dst"])
    assert digest(dst/"supervision.json")==spec["labels"]
    labels = read(dst/"supervision.json")
    checks = (0,25,49,85,86)
    videos,red = {},[]
    try:
        for t in range(100):
            assert all(r["frames"][t]["ns"]==spec["times"][t][1] for _,_,r in records)
            gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
            arrays = [gt,*[load_frame(p,k,t,r) for p,k,r in records]]
            if fixed:
                red.append([float(lamp(a)[0]) for a in arrays])
            for name,im in layout(arrays,t,fixed).items():
                if t==0:
                    videos[name] = encoder(out/(name+".mp4"),im.size)
                videos[name].stdin.write(im.tobytes())
                if t in checks:
                    im.save(out/f"{name}-{t:03}.png")
    finally:
        for handle in videos.values():
            handle.stdin.close()
        assert all(code==0 for code in [handle.wait() for handle in videos.values()])
    results = {}
    for name in videos:
        path = out/(name+".mp4")
        with Image.open(out/f"{name}-085.png") as im:
            info = probe(path,im.size)
        info["mae"] = {}
        cap = cv2.VideoCapture(str(path))
        try:
            for t in range(100):
                ok,a = cap.read()
                assert ok
                if t in checks:
                    ref = cv2.imread(str(out/f"{name}-{t:03}.png"))
                    value = float(cv2.absdiff(a,ref).mean())
                    assert value<5
                    info["mae"][str(t)] = value
            assert not cap.read()[0]
        finally:
            cap.release()
        results[name] = info
    lamps = []
    if fixed:
        brake = [r["optical"]["actors"][0]["state"][0] for r in labels]
        on,off = [np.array([v for v,b in zip(red,brake) if b is k]) for k in (True,False)]
        assert len(on)==20 and len(off)==78
        lamps = (on.mean(0)-off.mean(0)).tolist()
    write(out/"review.json",dict(source=digest(Path(__file__)),clip=spec["name"],videos=results,
          versions={k:digest(p/"audit.json") for p,k,_ in records},red_delta=lamps))


if __name__=="__main__":
    review(*map(Path,sys.argv[1:]))
