"""Show raw classes, not post-processed RGB. Read reference only after both runs close."""
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

from collect24 import digest,read,write
from diagnostics.echo31_score import check
from diagnostics.occlusion29_review import encoder
from diagnostics.trail30 import archive
from diagnostics.trail30_review import join,panel
from diagnostics.trail30_score import load_frame
from rebuild.codec import decode_rgb
from style28 import probe


def render(out,root,final):
    cv2.setNumThreads(1)
    a,b = [read(p/"audit.json") for p in (root,final)]
    assert all(read(p/"execution.json")["exit_code"]==0 for p in (root,final))
    assert all(a[k]==b[k] for k in ("weights","spec","sources","config"))
    spec = a["spec"]
    src,dst = Path(spec["src"]),Path(spec["dst"])
    labels = read(check(dst/"supervision.json",spec["labels"]))
    palette = np.array([[40,48,63],[255,190,87],[83,189,255],[83,189,255]],"u1")
    path = out/"classes.mp4"
    movie = None
    reference = {}
    try:
        for t,stamp in enumerate(spec["times"]):
            assert b["frames"][t]["ns"]==stamp[1]
            with np.load(check(root/f"{t:03}.npz",a["frames"][t])) as data:
                ids = data["decision"]
            with np.load(check(dst/f"{t:03}.npz",labels[t]["mask"])) as data:
                truth = data["target"]
            gt = decode_rgb((src/f"{t:03}_gt.png").read_bytes(),(720,1280,3),labels[t]["gt"])
            arrays = [gt,palette[truth],palette[ids],archive(t,0),load_frame(final,"boundary",t,b)]
            def area(x,y):
                return panel([Image.fromarray(im[y:y+368,x:x+560]) for im in arrays],
                             ["CARLA","参考类别","M 预测类别","原始 M","2.12"],t)
            canvas = join(area(220,94),area(720,274))
            if movie is None:
                movie = encoder(path,canvas.size)
            movie.stdin.write(canvas.tobytes())
            if t in (0,49,84,85,86):
                reference[t] = np.asarray(canvas)
                canvas.save(out/f"classes-{t:03}.png")
    finally:
        if movie is not None:
            movie.stdin.close()
            assert movie.wait()==0
    info = probe(path,canvas.size)
    decoder = cv2.VideoCapture(str(path))
    differences = []
    try:
        for t in range(100):
            ok,frame = decoder.read()
            assert ok
            if t in reference:
                differences.append(float(cv2.absdiff(reference[t],frame[:,:,::-1]).mean()))
        assert not decoder.read()[0] and max(differences)<5
    finally:
        decoder.release()
    write(out/"classes.json",dict(source=digest(Path(__file__)),base=digest(root/"audit.json"),
          final=digest(final/"audit.json"),video=info,mae=differences))


if __name__=="__main__":
    render(*map(Path,sys.argv[1:]))
