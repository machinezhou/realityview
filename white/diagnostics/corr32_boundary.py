"""Isolate background transport with a guard at FineRGB's final spatial layer."""
from pathlib import Path
import gc
import sys

import numpy as np
import torch
from torch.nn import functional as F

from collect24 import digest,read,write
from diagnostics.corr32 import module_hashes,sensor_record
from diagnostics.layer_readout import Recorder
from observation_choice import VerifiedGenerator
from diagnostics.corr32_pair import FrozenPair,background_fraction,route
from diagnostics.corr32_spread import NullGenerator,null_features,record,static
from diagnostics.echo31_trace import alter
from diagnostics.trail30 import CLIP,load,pixels,save,setup,windows


def protect_last(head,full,mixed,background):
    """Keep the original latent wherever the last depthwise convolution needs it."""
    def features(g):
        a = head.up(g)
        return head.out[:2](a+head.body(a))
    invalid = F.max_pool2d((~background[:,None]).float(),3,1,1)
    latent = torch.where(invalid>0,features(full),features(mixed))
    return head.out[2:](latent).float().sigmoid()


class BoundaryPair(FrozenPair):
    def __init__(self,cfg,weights):
        self.rec = Recorder(load(VerifiedGenerator,cfg,weights))
        self.empty = load(NullGenerator,cfg,weights)
        self.primary = self.secondary = None

    def step(self,x,src,sr):
        v,self.primary = record(self.rec,x,self.primary,src,sr)
        n,self.secondary = null_features(self.empty,x,v,self.secondary,src,sr)
        mask = static(x[1],x[4])
        mixed = route(v["G4"],n["G4"],background_fraction(x[1],x[4]))
        with torch.autocast("cuda",torch.bfloat16):
            out = protect_last(self.rec.net.rgb,v["G4"],mixed,mask)
        assert not ((out!=v["H2"])&~mask[:,None]).any()
        return dict(verified=v["H2"],boundary=out)


@torch.inference_mode()
def run(out,base,mode="clean"):
    ref = read(base/"audit.json")
    assert read(base/"execution.json")["exit_code"]==0
    assert all(digest(Path(p))==sha for p,sha in ref["source"].items())
    cfg,weights,info = setup(out,Path(ref["views"]))
    assert all(ref[k]==info[k] for k in ("spec","sources","weights","config","seed"))
    info["source"].update(ref["source"])
    info["source"].update(module_hashes(VerifiedGenerator))
    info["source"][str(Path(__file__).relative_to(Path.cwd()))] = digest(Path(__file__))
    info.update(variant="verified",variants=["verified","boundary"],entry="observation_choice.VerifiedGenerator",base=digest(base/"audit.json"))
    paths = [("",0,"clean")]
    if mode=="full":
        assert info["spec"]["name"]==CLIP
        paths += [(prefix+str(i),i,kind) for kind,prefix in (("body","car"),("ring","ring")) for i in (2,3)]
    else:
        assert mode=="clean"
    frames = [dict(ns=stamp,png={}) for _,stamp in info["spec"]["times"]]
    for prefix,actor,kind in paths:
        pair = BoundaryPair(cfg,weights)
        for start,x,src,sr in windows(cfg,info):
            inputs = alter(x,src,actor,kind) if actor else x
            result = pair.step(inputs,src,sr)
            for key,image in result.items():
                for i,im in enumerate(pixels(image)):
                    t = start+i
                    assert frames[t]["ns"]==sr[i]["ns"]
                    frames[t]["png"][prefix+key] = save(out,prefix+key,t,im)
            if not actor:
                net = pair.rec.net
                for i,row in enumerate(sr):
                    t = start+i
                    frames[t]["sensor"] = sensor_record(out,t,net.evidence[i])
                    p = out/f"{t:03}.npy"
                    with p.open("xb") as f:
                        np.save(f,net.stats[i].cpu().numpy())
                    frames[t]["stats"] = digest(p)
        del pair
        gc.collect()
    write(out/"audit.json",dict(**info,frames=frames,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
