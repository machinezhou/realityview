"""Strict, input-only 2.11 replay. Each probe starts from empty caches and state."""
import importlib
from pathlib import Path
import sys

import numpy as np
import torch

from collect24 import digest, write
from diagnostics.echo31_trace import alter
from diagnostics.trail30 import CLIP, load, pixels, save, setup, windows


def module_hashes(cls):
    files = {Path(__file__),Path("white/diagnostics/echo31_trace.py")}
    for base in cls.mro():
        if base.__module__.startswith("torch") or base is object:
            continue
        path = Path(importlib.import_module(base.__module__).__file__)
        files.add(path)
    return {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}


@torch.inference_mode()
def run(out,views,variant,entry,probes="none"):
    cfg,weights,info = setup(out,views)
    module,name = entry.rsplit(".",1)
    cls = getattr(importlib.import_module(module),name)
    info["source"].update(module_hashes(cls))
    info.update(entry=entry,variant=variant)
    assert probes in ("none","full")
    paths = [("",0,"clean")]
    if probes=="full":
        assert info["spec"]["name"]==CLIP
        paths += [("car"+str(i),i,"body") for i in (2,3)]+[("ring"+str(i),i,"ring") for i in (2,3)]
    frames = [dict(ns=t[1],png={}) for t in info["spec"]["times"]]
    for prefix,actor,mode in paths:
        state = None
        net = load(cls,cfg,weights)
        for start,x,source,sr in windows(cfg,info):
            v = alter(x,source,actor,mode) if actor else x
            with torch.autocast("cuda",torch.bfloat16):
                rgb,_,state,_,_ = net(v,state,source=source,snapshots=sr)
            for i,im in enumerate(pixels(rgb)):
                t = start+i
                frames[t]["png"][prefix+variant] = save(out,prefix+variant,t,im)
                if not actor:
                    p = out/f"{t:03}.npy"
                    np.save(p,net.stats[i].cpu().numpy())
                    frames[t]["stats"] = digest(p)
        del net
    write(out/"audit.json",dict(**info,frames=frames,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
