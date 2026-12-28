"""Same vehicle, pose, motion and joint training coverage. No weight loading."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from collect24 import digest, read, write



def study(out):
    cfg = read(Path("runs/m27train01/config.json"))
    path = Path(cfg["catalog"])
    assert digest(path)==cfg["catalog_sha"]
    catalog = read(path)
    old = Path("runs/s26geo05/observations.npy")
    meta = read(old.with_suffix(".json"))
    assert meta["data"]==digest(old)
    fit = Path("runs/m25train01/config.json")
    assert digest(fit)==meta["config"] and read(fit)["clips"]==catalog[:452]
    trajectories = read(Path("runs/s24r1/coverage.json"))["records"]
    samples = defaultdict(list)
    for j,*row in np.load(old):
        assert catalog[int(j)]["split"]=="train"
        samples[int(j)].append(row)
    result = defaultdict(list)
    count = 0
    for j,s in enumerate(catalog):
        if s["split"]!="train":
            continue
        count += 1
        src,dst = Path(s["src"]),Path(s["dst"])
        if j<452:
            cohort = trajectories.get(s["name"],{})
            group = cohort.get("route",s["name"])
            rig = read(src.parent/"rig.json")
            rows = np.array(samples[j]).reshape(-1,8)
        else:
            group = s["group"]
            assert digest(dst/"audit.json")==s["audit"]
            assert digest(dst/"coverage.npz")==read(dst/"audit.json")["coverage"]
            assert digest(dst/"inputs.json")==s["input_sha"]
            assert digest(src/"rig.json")==read(dst/"inputs.json")["rig"]
            rig = read(src/"rig.json")
            with np.load(dst/"coverage.npz") as data:
                rows = data["observations"]
        matched = {}
        for i in np.unique(rows[:,1]).astype(int):
            r = rows[rows[:,1]==i]
            name = "ego" if i==1 else (rig["fleet"][i-1]["model"] if "fleet" in rig else cohort["model"])
            t,_,x,y,yaw,gt,drawn,common = r.T
            valid = (common>500)&(3*common>=gt+drawn)
            continuous = (valid[1:]&valid[:-1]&(np.diff(t)==1))
            def add(key,take):
                ids = set(t[take].astype(int).tolist())
                if ids:
                    result[key].append([j,int(i),group,len(ids)])
                return ids
            if i==1:
                add("ego",valid)
            for k,model in enumerate(["dodge.charger_2020","lincoln.mkz_2017"],2):
                if name!=model or i==1:
                    continue
                ay = 135 if k==2 else 0
                angle = abs((yaw-ay+180)%360-180)<22.5
                # Match the camera-relative location and movement, not a map point.
                if k==2:
                    zone = (x>0)&(x<=25)&(abs(y)<=4)
                    motion = (np.diff(x)<-.1)&(np.diff(y)>.03)
                else:
                    zone = (abs(x)<2)&(y< -2)&(y> -5)
                    motion = np.hypot(np.diff(x),np.diff(y))<.05
                selected = valid&zone&angle
                add(str(k)+"Pose",selected)
                good = np.r_[False,continuous&selected[1:]&selected[:-1]&motion]
                matched[k] = matched.get(k,set())|add(str(k)+"Moving",good)
        both = matched.get(2,set())&matched.get(3,set())
        if both:
            result["both"].append([j,0,group,len(both)])
    summary = {key:dict(frames=sum(r[3] for r in result[key]),groups=len({r[2] for r in result[key]}))
               for key in ("ego","2Pose","2Moving","3Pose","3Moving","both")}
    assert count==960
    write(out/"coverage.json",dict(source=digest(Path(__file__)),catalog=digest(path),
          old=meta["data"],train=count,summary=summary,groups=result))
    print(summary)


if __name__=="__main__":
    study(Path(sys.argv[1]))
