"""Run frozen M without labels. Seal RGB and evidence before scoring."""
import importlib
from pathlib import Path
import sys

import numpy as np
import torch

from collect24 import digest, write
from diagnostics.echo31 import module_hashes
from diagnostics.echo31_trace import alter
from diagnostics.trail30 import CLIP, load, pixels, save, setup, windows


def sensor_record(root,t,record):
    (lens,y,x),score,count,patch,use = record
    p = root/f"sensor{t:03}.npz"
    with p.open("xb") as stream:
        np.savez(stream,cyx=torch.stack([lens,y,x]).short().cpu().numpy(),
                 score=score.half().cpu().numpy(),count=count.byte().cpu().numpy(),
                 patch=patch.half().cpu().numpy(),blocked=use.cpu().numpy())
    return digest(p)


@torch.inference_mode()
def replay(out,views,entry,variant,probes="none"):
    cfg,weights,info = setup(out,views)
    module,name = entry.rsplit(".",1)
    cls = getattr(importlib.import_module(module),name)
    info["source"].update(module_hashes(cls))
    info["source"][str(Path(__file__).relative_to(Path.cwd()))] = digest(Path(__file__))
    info.update(entry=entry,variant=variant)
    paths = [("",0,"clean")]
    if probes=="full":
        assert info["spec"]["name"]==CLIP
        paths += [(prefix+str(i),i,mode) for mode,prefix in (("body","car"),("ring","ring")) for i in (2,3)]
    else:
        assert probes=="none"
    frames = [dict(ns=stamp,png={}) for _,stamp in info["spec"]["times"]]
    for prefix,actor,mode in paths:
        state = None
        net = load(cls,cfg,weights)
        for start,x,source,sr in windows(cfg,info):
            inputs = alter(x,source,actor,mode) if actor else x
            with torch.autocast("cuda",torch.bfloat16):
                rgb,_,state,_,_ = net(inputs,state,source=source,snapshots=sr)
            for i,im in enumerate(pixels(rgb)):
                t = start+i
                frames[t]["png"][prefix+variant] = save(out,prefix+variant,t,im)
                if not actor:
                    if hasattr(net,"evidence"):
                        frames[t]["sensor"] = sensor_record(out,t,net.evidence[i])
                    p = out/f"{t:03}.npy"
                    with p.open("xb") as f:
                        np.save(f,net.stats[i].cpu().numpy())
                    frames[t]["stats"] = digest(p)
        del net
    write(out/"audit.json",dict(**info,frames=frames,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    replay(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
