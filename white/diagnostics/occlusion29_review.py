"""Verify paired uncompressed clips, inspect lamp signals, export synchronized comparisons."""
import hashlib
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from collect24 import guard, read, write
from style28 import FPS, H, N, W, probe, sha
from style28_review import DARK, FONT, GREEN, MATCH, WHITE, WITNESS, body_masks, lamp

CAPTURE = Path("runs/s27capturequeueAR0A1/e27blind14b0a1")
WALL = (896,282,1280,498)
VEHICLES = (576,373,960,589)
FRONT = (360,246,744,482)
PAIRS = ("before","after")


def summary(frames):
    metrics = {}
    for key in frames[0]["mae"]:
        a = np.array([row["mae"][key] for row in frames if key in row["mae"]])
        metrics[key] = dict(pixels=int(a[:,0].sum()),better=int((a[:,1]>a[:,2]).sum()),
                            mae=np.average(a[:,1:],axis=0,weights=a[:,0]).tolist())
    paths = {key:np.sum([[entry[key] for entry in row["paths"]] for row in frames],0).tolist()
             for key in frames[0]["paths"][0]}
    return dict(regions=metrics,paths=paths,
                window=np.mean([row["window"] for row in frames],0).tolist(),
                window_side=np.mean([row["window_side"] for row in frames],0).tolist(),
                edges={key:np.sum([row["edges"][key] for row in frames],0).tolist()
                       for key in frames[0]["edges"]})


def checked_images(t, obs, sources, hashes):
    target = Image.open(CAPTURE/f"{t:03}_gt.png").convert("RGB")
    if hashlib.sha256(target.tobytes()).hexdigest()!=obs["gt"]:
        raise ValueError("CARLA RGB mismatch")
    result = [target]
    for folder,expected in zip(sources,hashes,strict=True):
        path = folder/f"{t:03}.png"
        if sha(path)!=expected:
            raise ValueError(path)
        image = Image.open(path)
        if image.mode!="RGB" or image.size!=(W,H):
            raise ValueError(path)
        result.append(image)
    return result


def measure(t, images, obs, prev):
    path = MATCH/f"{t:03}.npz"
    if sha(path)!=obs["mask"]:
        raise ValueError(path)
    with np.load(path) as data:
        masks = body_masks(data["target"])
    arrays = [np.asarray(im) for im in images]
    row = dict(t=t,brake=obs["optical"]["actors"][0]["state"][0],
               red=[float(lamp(im)[0]) for im in arrays])
    if prev:
        changes = [cv2.absdiff(a,b) for a,b in zip(arrays,prev[0],strict=True)]
        for key,a,b in zip(("ego","side"),masks,prev[1],strict=True):
            row[key] = [float(change[a&b].mean()) for change in changes]
    return row,(arrays,masks)


def header(titles, width, height):
    canvas = Image.new("RGB",(width*len(titles),height+60),DARK)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(FONT,27,index=2)
    for i,name in enumerate(titles):
        color = GREEN if i==len(titles)-1 else WHITE
        draw.text((i*width+23,15),name,font=font,fill=color,anchor="lt")
    return canvas


def clock(canvas, t):
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((canvas.width-220,0,canvas.width,59),fill=DARK)
    draw.text((canvas.width-23,16),f"{t/FPS:.1f} s     /     {t:03}",anchor="rt",
              font=ImageFont.truetype(FONT,23,index=2),fill="#b0c3d8")


def compose(images, canvases, t):
    for canvas,pair in zip(canvases[:2],(images[1:3],images[3:5]),strict=True):
        canvas.paste(pair[0],(0,60))
        canvas.paste(pair[1],(W,60))
    for j,im in enumerate(images[:3]):
        for i,box in enumerate((WALL,VEHICLES)):
            tile = im.crop(box).resize((768,432),Image.Resampling.NEAREST)
            canvases[2].paste(tile,(768*j,60+432*i))
        tile = im.crop(FRONT).resize((768,472),Image.Resampling.NEAREST)
        canvases[3].paste(tile,(768*j,60))
    for canvas in canvases:
        clock(canvas,t)
    return [*canvases,images[2],images[4]]


def encoder(path, size):
    return subprocess.Popen(["ffmpeg","-v","error","-n","-f","rawvideo",
        "-s",f"{size[0]}x{size[1]}","-pix_fmt","rgb24","-r",str(FPS),"-i","-",
        "-an","-c:v","libx264","-pix_fmt","yuv420p","-crf","14","-preset","veryfast",
        "-threads","3","-movflags","+faststart",str(path)],stdin=subprocess.PIPE)


def verify_video(path, sample):
    record = probe(path,sample.size)
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,49)
        ok,pixels = cap.read()
        if not ok:
            raise ValueError(path)
        err = cv2.absdiff(np.asarray(sample),cv2.cvtColor(pixels,cv2.COLOR_BGR2RGB))
        cols = {2560:2,2304:3,1280:1}[sample.width]
        record["mae49"] = [float(col.mean()) for col in np.hsplit(err,cols)]
        if max(record["mae49"])>5:
            raise ValueError((path,record["mae49"]))
    finally:
        cap.release()
    return record


def run(out, raw, styled):
    guard(1_000_000_000)
    cv2.setNumThreads(2)
    for root in (raw,styled):
        status = read(root/"execution.json")
        if status["exit_code"]!=0 or status["stop_reason"] is not None:
            raise ValueError(root)
    replay,style = [read(root/"result.json") for root in (raw,styled)]
    if (style["input"]!=sha(raw/"result.json") or replay["labels"]!=WITNESS
            or sha(MATCH/"supervision.json")!=WITNESS or replay["clip"]!=CAPTURE.name):
        raise ValueError("Unmatched experiment")
    if any(sha(path)!=expected for path,expected in replay["source"].items()):
        raise ValueError("Replay implementation changed")
    labels = read(MATCH/"supervision.json")
    frames = replay["frames"]
    if len(labels)!=N or len(frames)!=N or list(map(len,style["frames"]))!=[N,N]:
        raise ValueError("Wrong number of frames")
    out.mkdir()
    sources = [root/key for root in (raw,styled) for key in PAIRS]
    canvases = [header([f"{tag}     /     原版",f"{tag}     /     C4 + D4 遮挡判断"],W,H)
                for tag in ("RealityView M","M  +  REGEN nuScenes")]
    for height in (864,472):
        canvases.append(header(["CARLA     /     参考","M     /     原版","M     /     遮挡判断"],768,height))
    files = [out/(k+".mp4") for k in ("M","nuScenes","detail","blue","M-after","nuScenes-after")]
    sizes = [c.size for c in canvases]+[(W,H)]*2
    pipes = []
    rows,prev = [],None
    try:
        for path,size in zip(files,sizes,strict=True):
            pipes.append(encoder(path,size))
        for t,(frame,obs) in enumerate(zip(frames,labels,strict=True)):
            if frame["t"]!=t or (t and frame["ns"]<=frames[t-1]["ns"]):
                raise ValueError(t)
            hashes = frame["sha"]+[branch[t] for branch in style["frames"]]
            images = checked_images(t,obs,sources,hashes)
            row,prev = measure(t,images,obs,prev)
            rows.append(row)
            results = compose(images,canvases,t)
            if t==49:
                samples = [im.copy() for im in results]
                for path,im in zip(files[:4],samples[:4],strict=True):
                    im.save(path.with_suffix(".png"))
            for pipe,im in zip(pipes,results,strict=True):
                pipe.stdin.write(im.tobytes())
    finally:
        for pipe in pipes:
            pipe.stdin.close()
        codes = [pipe.wait() for pipe in pipes]
    if any(codes):
        raise ValueError(codes)
    videos = {p.name:verify_video(p,im) for p,im in zip(files,samples,strict=True)}
    on,off = [np.array([r["red"] for r in rows if r["brake"] is state]) for state in (True,False)]
    assert (len(on),len(off))==(20,78)
    stats = dict(order=["CARLA","M","M_visible","nuScenes","nuScenes_visible"],
                 delta=(on.mean(0)-off.mean(0)).tolist(),gap=(on.min(0)-off.max(0)).tolist(),
                 **{key:np.mean([r[key] for r in rows[1:]],0).tolist() for key in ("ego","side")})
    write(out/"review.json",dict(inputs={str(p):sha(p/"result.json") for p in (raw,styled)},
        script=sha(__file__),scores=summary(frames),signal=stats,frames=rows,videos=videos))
    print(stats)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
