"""Pose-conditioned training support, fixed clip and complete expansion dev split."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

from collect24 import digest, read, write


def cell(x,y,yaw):
    distance = np.hypot(x,y)
    return (0 if y>2 else 2 if y< -2 else 1,
            0 if distance<8 else 1 if distance<20 else 2 if distance<40 else 3,
            int(np.floor(yaw/45+.5))%8)


def audit(out):
    cfg = read(Path("runs/m27train01/config.json"))
    path = Path(cfg["catalog"])
    catalog = read(path)
    assert digest(path)==cfg["catalog_sha"]
    previous = Path("runs/s26geo05/observations.npy")
    meta = read(previous.with_suffix(".json"))
    fit = Path("runs/m25train01/config.json")
    assert digest(previous)==meta["data"] and digest(fit)==meta["config"]
    assert read(fit)["clips"]==catalog[:452]
    trajectories = read(Path("runs/s24r1/coverage.json"))["records"]
    old = defaultdict(list)
    for j,*row in np.load(previous):
        assert catalog[int(j)]["split"]=="train"
        old[int(j)].append(row)
    groups = defaultdict(set)
    frames = Counter()
    tests = defaultdict(Counter)
    count = 0
    for j,s in enumerate(catalog):
        train = s["split"]=="train"
        if not train and not (s["name"].startswith("e27dev") or s["name"]=="e27blind14b0a1"):
            continue
        count += train
        src,dst = Path(s["src"]),Path(s["dst"])
        if j<452:
            cohort = trajectories.get(s["name"],{})
            group = cohort.get("route",s["name"])
            rig = read(src.parent/"rig.json")
            rows = old[j]
        else:
            group = s["group"]
            assert digest(dst/"audit.json")==s["audit"]
            assert digest(dst/"coverage.npz")==read(dst/"audit.json")["coverage"]
            assert digest(dst/"inputs.json")==s["input_sha"]
            assert digest(src/"rig.json")==read(dst/"inputs.json")["rig"]
            rig = read(src/"rig.json")
            with np.load(dst/"coverage.npz") as data:
                rows = data["observations"]
        for t,i,x,y,yaw,gt,drawn,common in rows:
            if i<=1 or common<=500 or 3*common<gt+drawn:
                continue
            model = rig["fleet"][int(i)-1]["model"] if "fleet" in rig else cohort["model"]
            key = (model,*cell(x,y,yaw))
            if train:
                frames[key] += 1
                groups[key].add(group)
            else:
                tests[s["name"]][(int(i),key)] += 1
        if not train:
            tests[s["name"]]  # Keep scenes without a qualifying observation.
    assert count==960 and len(tests)==11
    result = {s:[dict(actor=i,cell=k,target=n,train=frames[k],groups=len(groups[k]))
                  for (i,k),n in counter.most_common()] for s,counter in tests.items()}
    write(out/"coverage.json",dict(source=digest(Path(__file__)),catalog=cfg["catalog_sha"],old=meta["data"],clips=result))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
