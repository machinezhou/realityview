"""Replay a whole existing development split without any reference pixels."""
from pathlib import Path
import sys

import numpy as np
import torch

from bearing_recall import ContactGenerator
from collect24 import digest, write
from diagnostics.echo31 import module_hashes
from diagnostics.trail30 import load, pixels, save, setup, windows
from volume_visibility import VolumeGenerator


@torch.inference_mode()
def replay(out,views):
    cfg,weights,info = setup(out,views)
    assert info["spec"]["split"]=="dev"
    info["source"].update(module_hashes(VolumeGenerator))
    models = {k:load(cls,cfg,weights) for k,cls in (("contact",ContactGenerator),("volume",VolumeGenerator))}
    state = {}
    frames = []
    for start,x,source,sr in windows(cfg,info):
        motion = x[5].half().cpu().numpy()
        valid = ((x[6][:,3]&2)>0).cpu().numpy()
        for i,item in enumerate(sr):
            p = out/f"{start+i:03}.npz"
            np.savez(p,motion=motion[i],valid=valid[i])
            frames.append(dict(ns=item["ns"],geom=digest(p),png={}))
        for name,net in models.items():
            with torch.autocast("cuda",torch.bfloat16):
                rgb,_,state[name],_,_ = net(x,state.get(name),source=source,snapshots=sr)
            for i,im in enumerate(pixels(rgb)):
                frames[start+i]["png"][name] = save(out,name,start+i,im)
    write(out/"audit.json",dict(**info,frames=frames,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    replay(*map(Path,sys.argv[1:]))
