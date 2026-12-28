"""Check a new display export against the Town05 configuration and source chain."""
from pathlib import Path
import sys

import cv2
import numpy as np

from city34_video import N, rgb, source
from collect24 import digest, read, write
from diagnostics.trail30_evidence import selected
from rebuild.codec import decode_rgb


def summarize(levels):
    levels = np.asarray(levels)
    jumps = np.abs(np.diff(levels))
    return dict(min_frame=int(levels.argmin()),max_frame=int(levels.argmax()),
                min=round(float(levels.min()),2),max=round(float(levels.max()),2),
                largest_change=round(float(jumps.max()),2),at_frame=int(jumps.argmax())+1)


def review(job):
    original = read(Path("reports/white/city34.json"))
    old_path = Path("runs/city34nsr/config.json")
    assert digest(old_path)==original["videos"]["nsr"]["config"]
    old = read(old_path)
    cfg = read(job/"config.json")
    for k in old.keys()-{"base","input_sha","geometry","script","prompt"}:
        assert cfg[k]==old[k], k
    base = Path(cfg["base"])
    data = source(base)
    geom = Path(data["geom"])
    geometry = read(geom/"geometry.json")
    take = Path(geometry["take"])
    scene = read(take/"take.json")
    video = read(job/"video.json")
    seal = read(job/"sealed.json")
    stages = dict(take=selected(take/"take.json"),geometry=selected(geom/"geometry.json"),
                  M=selected(base/"sealed.json"),nsr=selected(job/"video.json"))
    assert data["weights"]==original["weights"] and data["reference_replay"]==original["version"]
    assert data["seed"]==original["seed"] and cfg["input_sha"]==stages["M"]["sha256"]
    assert geometry["input_sha"]==stages["take"]["sha256"] and scene["rig"]==digest(take/"rig.json")
    assert cfg["geometry"]==data["geometry"]==stages["geometry"]["sha256"]
    assert seal["config"]==digest(job/"config.json") and seal["controls"]==digest(job/"controls.json")
    assert video["seal"]==digest(job/"sealed.json") and video["sha"]==digest(job/video["video"])
    assert len(video["mae"])==video["frames"]==N and float(video["duration"])==N/10
    assert [video["width"],video["height"]]==original["videos"]["nsr"]["size"]
    assert len(scene["frames"])==N+1 and all(digest(Path(p))==h for p,h in scene["source"].items())
    for receipt,name in [(cfg,"nsr"),(data,"m"),(geometry,"geometry"),(video,"video")]:
        assert digest(Path(__file__).with_name("city34_"+name+".py"))==receipt["script"]
    levels = {k:[] for k in ("reference","M","nsr")}
    for t,(a,b,m,n) in enumerate(zip(scene["frames"],geometry["records"],data["frames"],seal["frames"],strict=True)):
        assert a["ns"]==b["ns"]==m["ns"]==n["ns"]
        assert m["t"]==n["t"]==t and n["input"]==m["png"]
        assert a["frame"]==scene["frames"][0]["frame"]+t
        assert abs(a["ns"]-scene["frames"][0]["ns"]-t*10**8)<10000
        if t==N:
            continue
        # Evaluation only. Reference data are read after both models have exited.
        ref = decode_rgb((take/f"{t:03}_reference.png").read_bytes(),(720,1280,3),a["reference"])
        for key,im in zip(levels,[ref[:,16:-16],rgb(base,m)[:,16:-16],rgb(job,n)],strict=True):
            levels[key].append(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).mean())
    return dict(town=read(take/"rig.json")["map"],video=str(job/video["video"]),stages=stages,
                mp4=video["sha"],size=[video["width"],video["height"]],fps=data["fps"],frames=N,
                max_encoding_mae=round(max(video["mae"]),4),ns0=scene["frames"][0]["ns"],
                ns_endpoint=scene["frames"][-1]["ns"],prompt=cfg["prompt"],config=seal["config"],
                controls=seal["controls"],source=scene["source"],weights=data["weights"],
                matching_config=digest(old_path),options=cfg["options"],upstream=cfg["code"],
                gray_mean={key:summarize(v) for key,v in levels.items()})


if __name__=="__main__":
    cv2.setNumThreads(1)
    write(Path(sys.argv[1]),dict(script=digest(Path(__file__)),clips=[review(Path(p)) for p in sys.argv[2:]]))
