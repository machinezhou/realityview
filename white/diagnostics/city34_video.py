"""Native independent clips. No captions or rescaling. Verify every PTS and decoded frame."""
from pathlib import Path
import json
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

from collect24 import digest, guard, read, write
from diagnostics.occlusion29_review import encoder

N = 200
NAMES = {"M":"M-2.12", "hyper":"HyPER-GAN-DLSS5", "nuscenes":"REGEN-nuScenes",
         "city":"REGEN-Cityscapes", "kitti":"REGEN-KITTI", "flux":"REGEN-Flux",
         "control":"ControlNet-RealisticVision", "nsr":"NeuralSRender"}


def source(base):
    assert read(base/"execution.json")["exit_code"] == 0
    seal = read(base/"sealed.json")
    assert seal["variant"]=="boundary" and seal["display_frames"]==N and len(seal["frames"])==N+1
    assert seal["fps"]==10 and seal["entry"]=="observation_choice.ChoiceGenerator"
    return seal


def rgb(root,row):
    p = root/"frames"/f"{row['t']:03}.png"
    assert digest(p)==row["png"]
    with Image.open(p) as im:
        assert im.mode=="RGB"
        return np.array(im)


def save_frame(out, t, image, parent):
    assert image.dtype==np.uint8 and np.ptp(image)>0 and image.shape[2]==3
    path = out/"frames"/f"{t:03}.png"
    with path.open("xb") as f:
        Image.fromarray(image).save(f, format="PNG", compress_level=1)
    return dict(t=t,ns=parent["ns"],input=parent["png"],png=digest(path))


def export(out,key,root,rows):
    path = out/(NAMES[key]+".mp4")
    assert len(rows)>=N and len({r["png"] for r in rows[:N]})>N//2
    size = rgb(root,rows[0]).shape[1::-1]
    pipe = encoder(path,size)
    try:
        for t,row in enumerate(rows[:N]):
            assert row["t"]==t and abs(row["ns"]-rows[0]["ns"]-10**8*t)<10000
            a = rgb(root,row)
            assert a.shape[1::-1]==size
            pipe.stdin.write(a.tobytes())
    finally:
        pipe.stdin.close()
        assert pipe.wait()==0
    raw = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,duration:frame=best_effort_timestamp_time",
        "-of","json",str(path)])
    probe = json.loads(raw)
    stream, = probe["streams"]
    assert (stream["width"],stream["height"])==size and stream["codec_name"]=="h264"
    assert [float(r["best_effort_timestamp_time"]) for r in probe["frames"]]==[i/10 for i in range(N)]
    assert float(stream["duration"])==20
    cap = cv2.VideoCapture(str(path))
    scores = []
    try:
        for row in rows[:N]:
            ok,frame = cap.read()
            assert ok
            scores.append(float(cv2.absdiff(frame,rgb(root,row)[:,:,::-1]).mean()))
        assert not cap.read()[0] and max(scores)<6
    finally:
        cap.release()
    write(out/"video.json",dict(video=path.name,sha=digest(path),frames=N,**stream,mae=scores,
          seal=digest(root/"sealed.json"),script=digest(Path(__file__))))
    print(key,path,size,max(scores),flush=True)


def infer(out,key,base):
    cv2.setNumThreads(1)
    guard(2_000_000_000)
    data = source(base)
    if key=="M":
        return export(out,key,base,data["frames"])
    import torch
    from style28 import CONTROL, SEED, gan, diffusion
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    cfg = dict(key=key,seed=SEED,base=str(base),updates=0,model=digest(base/"sealed.json"),
               script=digest(Path(__file__)),runner=digest(Path(__file__).with_name("style28.py")),
               torch=str(torch.__version__))
    if key=="control":
        CONTROL["prompt"] = CONTROL["prompt"].replace("a divided highway","an urban intersection")
        model = diffusion(cfg,out)
    else:
        model = gan(key,cfg)
    old = read(Path("runs/style28"+("controlc" if key=="control" else key))/"config.json")
    for k in (("artifacts","precision","canny") if key=="control" else ("source","weights","precision","parameters")):
        assert old[k]==cfg[k]
    write(out/"config.json",cfg)
    (out/"frames").mkdir()
    rows = []
    with torch.inference_mode():
        for t,row in enumerate(data["frames"][:N]):
            result = model(rgb(base,row))
            assert result.shape==(720,1280,3)
            record = save_frame(out,t,result,row)
            if key=="control":
                p = out/"edges"/f"{t:03}.png"
                Image.fromarray(model.edge).save(p)
                record["edge"] = digest(p)
            rows.append(record)
    write(out/"sealed.json",dict(frames=rows,config=digest(out/"config.json"),
          peak_bytes=torch.cuda.max_memory_allocated()))
    export(out,key,out,rows)


if __name__=="__main__":
    infer(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
