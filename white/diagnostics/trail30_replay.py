"""Sealed, input-only replays. Model paths and perturbations have separate state."""
from pathlib import Path
import sys

import torch

from background_visibility import BackgroundGenerator
from collect24 import digest, write
from diagnostics.trail30 import CLIP, load, patch, pixels, save, setup, windows
from diagnostics.layer_readout import Recorder
from source_visibility import first_surface


def record(recorder,x,state,source,sr):
    def add_context(mod,args,kwargs):
        return args,dict(kwargs,source=source,snapshots=sr)
    hook = recorder.net.register_forward_pre_hook(add_context,with_kwargs=True)
    try:
        data,h = recorder(x,state)
        rgb = pixels(data["H2"])
        owner = first_surface(source,data["coarseGrid"])[1]
        weights = data["weights"].reshape_as(owner)
        absent = x[1][:,4::8,4::8]<=0
        hits = (weights*((owner>0)&(owner<1024))).sum((1,2))
        assert not torch.any(hits[absent])
        return rgb,h
    finally:
        recorder.data = {}
        hook.remove()


@torch.inference_mode()
def run(out,views):
    cfg,weights,receipt = setup(out,views)
    receipt["source"].update({str(p):digest(p) for p in
                              (Path(__file__),Path("white/background_visibility.py"))})
    main = receipt["spec"]["name"]==CLIP
    paths = ["fixed","only"]+(["car2fixed","car3fixed"] if main else [])
    nets = {key:load(BackgroundGenerator,cfg,weights) for key in paths}
    # No history change in the C4-only ablation.
    from temporal import Temporal
    nets["only"].warp_history = Temporal.warp_history.__get__(nets["only"])
    recorder = Recorder(nets["fixed"])
    states,frames = {},[]
    for start,x,source,sr in windows(cfg,receipt):
        ims = {}
        for key,net in nets.items():
            if key=="fixed":
                ims[key],states[key] = record(recorder,x,states.get(key),source,sr)
                continue
            v = patch(x,source,int(key[3])) if key.startswith("car") else x
            with torch.autocast("cuda",torch.bfloat16):
                rgb,_,states[key],_,_ = net(v,states.get(key),source=source,snapshots=sr)
            ims[key] = pixels(rgb)
        for i in range(4):
            frames.append(dict(ns=sr[i]["ns"],png={k:save(out,k,start+i,v[i]) for k,v in ims.items()}))
    write(out/"audit.json",dict(**receipt,frames=frames,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
