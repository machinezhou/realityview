"""Independent optional static source-memory experiment on frozen M."""
from pathlib import Path
import sys

import numpy as np
import torch

from collect24 import digest, write
from diagnostics.trail30 import CLIP, load, patch, pixels, save, setup, windows
from static_recall import RecallGenerator


@torch.inference_mode()
def run(out,views,mode=Path("recall")):
    cfg,weights,receipt = setup(out,views)
    receipt["source"].update({str(p):digest(p) for p in
                              (Path(__file__),Path("white/background_visibility.py"),Path("white/static_recall.py"))})
    name = str(mode)
    if name=="direction":
        from diagnostics.trail30_direction import DirectionGenerator
        cls = DirectionGenerator
        path = Path("white/diagnostics/trail30_direction.py")
        receipt["source"][str(path)] = digest(path)
    elif name in ("bearing","contact"):
        from bearing_recall import BearingGenerator, ContactGenerator
        cls = ContactGenerator if name=="contact" else BearingGenerator
        path = Path("white/bearing_recall.py")
        receipt["source"][str(path)] = digest(path)
    elif name=="recall":
        cls = RecallGenerator
    else:
        raise ValueError(name)
    keys = [name]+(["car2"+name,"car3"+name] if receipt["spec"]["name"]==CLIP else [])
    frames = [dict(ns=r[1],png={}) for r in receipt["spec"]["times"]]
    for key in keys:
        net = load(cls,cfg,weights)
        state = None
        for start,x,source,sr in windows(cfg,receipt):
            v = patch(x,source,int(key[3])) if key.startswith("car") else x
            with torch.autocast("cuda",torch.bfloat16):
                rgb,_,state,_,_ = net(v,state,source=source,snapshots=sr)
            for i,im in enumerate(pixels(rgb)):
                t = start+i
                frames[t]["png"][key] = save(out,key,t,im)
                if key==name:
                    p = out/f"{t:03}.npy"
                    np.save(p,net.stats[i].cpu().numpy())
                    frames[t]["stats"] = digest(p)
        del net
    write(out/"audit.json",dict(**receipt,frames=frames,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
