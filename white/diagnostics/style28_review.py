"""Check complete runs and make synchronized contact sheets from lossless frames."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from collect24 import guard
from style28 import INPUT, CANDIDATES, N, W, H, FPS, frame, probe, save, sha

NAMES = {"input":"M  /  96K","hyper":"HyPER-GAN  /  DLSS 5","flux":"REGEN  /  Flux",
         "city":"REGEN  /  Cityscapes","kitti":"REGEN  /  KITTI","nuscenes":"REGEN  /  nuScenes",
         "control":"ControlNet  +  Realistic Vision"}
GROUPS = {"compare-a":["input","hyper","flux","control"],"compare-b":["input","city","kitti","nuscenes"]}
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
MATCH = Path("runs/s27matchqueueAR0A1/e27blind14b0a1")
WITNESS = "17de77a3b568d1ee413b57e69e6ead3f235a1ad562141cdefe5ba709495a3274"
DARK = "#0b1421"
WHITE = "#eef4fa"
GREEN = "#53e1c2"


def load(p):
    return json.loads(p.read_text())


def check_root(key, root):
    log=load(root/"execution.json")
    if log["exit_code"]!=0 or log["stop_reason"] is not None:
        raise ValueError(root)
    result=load(root/("manifest.json" if key=="input" else "result.json"))
    if probe(root/"video.mp4",(W,H))!=result["preview"]:
        raise ValueError("Video changed")
    if key!="input":
        cfg=load(root/"config.json")
        if cfg["key"]!=key or cfg["input_manifest"]!=sha(INPUT/"manifest.json"):
            raise ValueError("Wrong input")
        script=root/"runner.py" if (root/"runner.py").is_file() else Path(__file__).with_name("style28.py")
        if cfg["script"]!=sha(script):
            raise ValueError("Different runner")
    return result


def lamp(im):
    # Both projected brake regions are stationary here; use the same source coordinates in every run.
    samples=np.concatenate([im[524:529,x:x+12].reshape(-1,3) for x in (602,666)])
    return samples.mean(0)


def body_masks(ids):
    kernel=np.ones((9,9),"u1")
    inner=[cv2.erode((ids==q).astype("u1"),kernel).astype(bool) for q in (1,3)]
    inner[0][510:]=False
    return inner


def analyze(key, root, records, supervision):
    with (root/"resources.csv").open() as f:
        peak=max(int(r["gpu_used_mib"] or 0) for r in csv.DictReader(f))
    metrics,prev=[],None
    for i,obs in enumerate(supervision):
        path=frame(root,i)
        if sha(path)!=records["frames"][i]:
            raise ValueError(path)
        im=np.asarray(Image.open(path))
        r,g,b=lamp(im)
        state=obs["optical"]["actors"][0]["state"][0]
        row=dict(frame=i,brake=state,red=float(r),excess=float(r-(g+b)/2))
        if prev is not None:
            ids=obs["masks"]
            dif=cv2.absdiff(prev,im)
            for j,k in enumerate(("ego","side")):
                keep=ids[j]&supervision[i-1]["masks"][j]
                row[k]=float(dif[keep].mean())
        prev=im
        metrics.append(row)
    summary=dict(peak_device_mib=peak,elapsed_s=load(root/"execution.json")["elapsed_s"])
    for m in ("red","excess"):
        on=np.array([row[m] for row in metrics if row["brake"] is True])
        off=np.array([row[m] for row in metrics if row["brake"] is False])
        summary[m+"_delta"]=float(on.mean()-off.mean())
        summary[m+"_separation"]=float(on.min()-off.max())
    for m in ("ego","side"):
        v=np.array([row[m] for row in metrics[1:]])
        summary[m+"_change"]=float(v.mean())
        summary[m+"_p95"]=float(np.percentile(v,95))
        summary[m+"_max_t"]=int(v.argmax()+1)
    if key!="input":
        summary.update({k:records[k] for k in ("allocated_mib","mean_ms","median_ms","p95_ms")})
        summary["load_s"]=load(root/"config.json")["load_s"]
    return dict(summary=summary,per_frame=metrics)


def grid(keys,roots,path):
    w,h,bar=960,540,38
    size=(2*w,2*(h+bar))
    canvas=Image.new("RGB",size,DARK)
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype(FONT,21,index=2)
    for j,k in enumerate(keys):
        x,y=j%2*w,j//2*(h+bar)
        draw.text((x+16,y+8),NAMES[k],font=font,fill=GREEN if k=="input" else WHITE,anchor="lt")
    command=["ffmpeg","-v","error","-n","-f","rawvideo","-s",f"{size[0]}x{size[1]}",
             "-pix_fmt","rgb24","-r",str(FPS),"-i","-","-an","-c:v","libx264","-crf","15",
             "-pix_fmt","yuv420p","-threads","6","-preset","fast","-movflags","+faststart",str(path)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as pipe:
        for i in range(N):
            draw.rectangle((w-156,0,w-1,bar-1),fill=DARK)
            draw.text((w-16,8),f"{i/FPS:04.1f} s    {i:03d}",font=font,fill="#acbbce",anchor="rt")
            for j,k in enumerate(keys):
                tile=Image.open(frame(roots[k],i)).resize((w,h),Image.Resampling.LANCZOS)
                canvas.paste(tile,(j%2*w,j//2*(h+bar)+bar))
            pipe.stdin.write(canvas.tobytes())
    if pipe.returncode:
        raise ValueError(path)
    return probe(path,size)


def pair(key,root,dst):
    """Both halves are the original size. The label band is outside the source pixels."""
    a=check_root("input",INPUT)
    b=check_root(key,root)
    dst.mkdir(exist_ok=True)
    path=dst/(key+".mp4")
    meta=dst/(key+".json")
    # Existing pairs must have the same source videos, timing and output hash.
    sources=[a["preview"]["sha256"],b["preview"]["sha256"]]
    if meta.exists():
        saved=load(meta)
        if saved["inputs"]!=sources or saved["output"]!=probe(path,(2*W,H+58)):
            raise ValueError(path)
        return saved["output"]
    header=dst/(key+"-header.png")
    title=Image.new("RGB",(2*W,58),DARK)
    draw=ImageDraw.Draw(title)
    font=ImageFont.truetype(FONT,28,index=2)
    draw.text((28,14),"原始输出    /    RealityView M  ·  96K",font=font,fill=WHITE,anchor="lt")
    draw.text((W+28,14),NAMES[key],font=font,fill=GREEN,anchor="lt")
    with header.open("xb") as f:
        title.save(f,format="PNG")
    subprocess.run(["ffmpeg","-v","error","-n","-framerate",str(FPS),"-i",str(INPUT/"frames/%03d.png"),
        "-framerate",str(FPS),"-i",str(root/"frames/%03d.png"),"-loop","1","-framerate",str(FPS),"-i",str(header),
        "-filter_complex","[0:v][1:v]hstack=inputs=2:shortest=1[ab];[2:v][ab]vstack=inputs=2:shortest=1,format=yuv420p[v]",
        "-map","[v]","-frames:v",str(N),"-c:v","libx264","-crf","14","-preset","veryfast",
        "-movflags","+faststart",str(path)],check=True)
    info=probe(path,(2*W,H+58))
    save(meta,dict(output=info,inputs=sources))
    return info


def sheet(roots,t,path):
    cw=1480
    canvas=Image.new("RGB",(cw,94+184*len(NAMES)),DARK)
    draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype(FONT,21,index=2)
    reg=ImageFont.truetype(FONT_REG,18,index=2)
    draw.text((22,13),f"RealityView    /    同帧对比        {t/10:.1f} 秒     ·     1280 × 720",font=font,fill=GREEN,anchor="lt")
    with np.load(MATCH/f"{t:03}.npz") as mask:
        yy,xx=np.where(mask["target"]==2)
    left,top=int((xx.min()+xx.max())//2-137),int((yy.min()+yy.max())//2-90)
    boxes=[("全景",(0,0,1280,720),320),("自车与右车",(562,384,922,564),360),
           ("右墙",(1000,320,1280,500),280),("前车与道路",(left,top,left+275,top+180),275)]
    x=192
    for name,_,width in boxes:
        draw.text((x,60),name,font=reg,fill="#aabbcd",anchor="lt")
        x+=width+12
    for j,key in enumerate(NAMES):
        y=94+184*j
        parts=NAMES[key].replace("  +  ","  /  ").split("  /  ")
        draw.text((22,y+62),parts[0],font=font,fill=GREEN if j==0 else WHITE,anchor="lt")
        draw.text((22,y+94),parts[1],font=reg,fill="#aabbcd",anchor="lt")
        im=Image.open(frame(roots[key],t))
        x=192
        for _,box,width in boxes:
            area=im.crop(box)
            if area.width!=width:
                area=area.resize((width,180),Image.Resampling.LANCZOS)
            canvas.paste(area,(x,y))
            x+=width+12
    canvas.save(path)


def consecutive(roots,out):
    for start in (42,48,62,74,97):
        # Excerpts at native scale. All three consecutive frames use the same crop.
        box=(560,394,920,564) if start in (42,62) else (975,305,1280,475) if start==48 else (370,300,830,500)
        w,h=box[2]-box[0],box[3]-box[1]
        canvas=Image.new("RGB",(3*w+184,len(NAMES)*(h+2)+34),DARK)
        draw=ImageDraw.Draw(canvas)
        font=ImageFont.truetype(FONT_REG,17,index=2)
        for j,key in enumerate(NAMES):
            y=34+j*(h+2)
            draw.text((6,y+54),NAMES[key].replace("  +  ","\n").replace("  /  ","\n"),font=font,fill=WHITE)
            for t in range(3):
                x=180+t*w
                if j==0:
                    draw.text((x,2),f"{(start+t)/10:.1f} s",fill=GREEN,font=font)
                canvas.paste(Image.open(frame(roots[key],start+t)).crop(box),(x,y))
        canvas.save(out/f"sequence-{start}.png")


def run(out,roots):
    guard(2_000_000_000)
    cv2.setNumThreads(2)
    if sha(MATCH/"supervision.json")!=WITNESS:
        raise ValueError("Wrong labels")
    supervision=load(MATCH/"supervision.json")
    if len(supervision)!=N:
        raise ValueError("Wrong length")
    for t,row in enumerate(supervision):
        path=MATCH/f"{t:03}.npz"
        if sha(path)!=row["mask"]:
            raise ValueError(path)
        with np.load(path) as d:
            row["masks"]=body_masks(d["target"])
    out.mkdir(exist_ok=False)
    stats={}
    for k,r in roots.items():
        records=check_root(k,r)
        stats[k]=analyze(k,r,records,supervision)
        print(k,stats[k]["summary"],flush=True)
    save(out/"measure.json",stats)
    for t in (0,49,75,99):
        sheet(roots,t,out/f"sheet-{t}.png")
    consecutive(roots,out)
    videos={name:grid(keys,roots,out/(name+".mp4")) for name,keys in GROUPS.items()}
    pairs={k:pair(k,roots[k],out.parent/"style28pairs") for k in CANDIDATES}
    save(out/"verified.json",dict(script=sha(__file__),paths={k:str(v) for k,v in roots.items()},
                                  videos=videos,pairs=pairs))


if __name__=="__main__":
    paths={key:Path("runs/style28"+key) for key in ("input",*CANDIDATES)}
    for override in sys.argv[2:]:
        key,path=override.split("=",1)
        paths[key]=Path(path)
    run(Path(sys.argv[1]),paths)
