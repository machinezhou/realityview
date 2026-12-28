"""Gather local full-screen exports, check seals and measure ego rear lamp response."""
from pathlib import Path
import os
import sys

import cv2
import numpy as np

from city34_video import N, NAMES, rgb, source
from collect24 import digest, read, write
from diagnostics.trail30_evidence import selected
from style28_review import lamp


def inspect(out, key, job, base, data, states):
    path = job/"video.json"
    receipt = selected(path)
    video = read(path)
    assert video["video"]==NAMES[key]+".mp4"
    assert len(video["mae"])==video["frames"]==N and float(video["duration"])==N/10
    assert video["sha"]==digest(job/video["video"])
    assert video["script"]==digest(Path(__file__).with_name("city34_video.py"))
    root = base if key=="M" else job
    assert video["seal"]==digest(root/"sealed.json")
    seal = read(root/"sealed.json")
    if key!="M":
        assert seal["config"]==digest(root/"config.json")
        cfg = read(root/"config.json")
        assert cfg.get("input_sha",cfg.get("model"))==digest(base/"sealed.json")
        assert cfg["updates"]==0
        receipt.update(config=seal["config"], script=cfg["script"])
        if key=="nsr":
            receipt.update(versions=cfg["versions"],revisions=cfg["revisions"],
                           weights=cfg["models"],code=cfg["code"],options=cfg["options"])
        elif key=="control":
            receipt.update(artifacts=[v["sha256"] for v in cfg["artifacts"]],settings=cfg["settings"])
        else:
            receipt.update(weights=cfg["weights"]["sha256"],source=cfg["source"]["sha256"])
    samples = []
    for i,row in enumerate(seal["frames"][:N]):
        assert row["t"]==i and row["ns"]==data["frames"][i]["ns"]
        if key!="M":
            assert row["input"]==data["frames"][i]["png"]
        im = rgb(root,row)
        if key=="nsr":
            # Map aperture coordinates to the centre crop followed by a 2/3 resize.
            pixels = np.stack([im[349:353,x:x+8,0] for x in (391,433)])
            samples.append(float(pixels.mean()))
        else:
            samples.append(float(lamp(im)[0]))
    on,off = [np.array([r for r,state in zip(samples,states,strict=True) if state is flag])
              for flag in (True,False)]
    receipt.update(mp4=video["sha"],seal=video["seal"],codec=video["codec_name"],frames=N,
                   size=[video["width"],video["height"]],max_mae=max(video["mae"]),
                   lamp_delta=float(on.mean()-off.mean()),gap=float(on.min()-off.max()))
    os.link(job/video["video"],out/video["video"])
    return receipt


def review(out, base, nsr):
    cv2.setNumThreads(1)
    data = source(base)
    geom = Path(data["geom"])
    assert digest(geom/"geometry.json")==data["geometry"]
    geometry = read(geom/"geometry.json")
    take = Path(geometry["take"])
    assert digest(take/"take.json")==geometry["input_sha"]
    rows = read(take/"take.json")["frames"]
    states = []
    for i,item in enumerate(rows[:N]):
        path = take/f"{i:03}.json"
        assert item["sr"]==digest(path) and item["ns"]==data["frames"][i]["ns"]
        states.append(read(path)["ego_lights"][0])
    assert (states.count(True),states.count(False))==(59,138)
    clips = {}
    for key in NAMES:
        job = nsr if key=="nsr" else Path("runs")/("city34video"+key)
        clips[key] = inspect(out,key,job,base,data,states)
        print(key,round(clips[key]["lamp_delta"],2),round(clips[key]["gap"],2))
    write(out/"review.json",dict(source=digest(Path(__file__)),scene=selected(take/"take.json"),
          geometry=selected(geom/"geometry.json"),M=selected(base/"sealed.json"),
          weights=data["weights"],seed=data["seed"],version=data["reference_replay"],
          timestamps_ns=[r["ns"] for r in rows],display_frames=N,fps=10,
          brake_on=states.count(True),brake_off=states.count(False),videos=clips))


if __name__=="__main__":
    review(*map(Path,sys.argv[1:]))
