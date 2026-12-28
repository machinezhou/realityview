"""Paired frozen replay, primary and background-conditioned G4, with no changes to M."""
import gc
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
import numpy as np

from collect24 import digest,write
from diagnostics.corr32 import module_hashes,sensor_record
from diagnostics.corr32_spread import NullGenerator,null_features,record,static
from diagnostics.echo31_trace import alter
from diagnostics.layer_readout import Recorder
from diagnostics.trail30 import CLIP,load,pixels,save,setup,windows
from fine_recall import FineGenerator


def background_fraction(depth,identity):
    # G4 has a 4 x 4 output tile. A mixed tile should not route its whole
    # feature vector according to the identity at just one sample.
    return F.avg_pool2d(static(depth,identity)[:,None].float(),4,4)


def route(full,background,fraction):
    # Interpolate only the features. End points are bit-identical to their source.
    return torch.lerp(full.float(),background.float(),fraction).to(full.dtype)


def protect(fraction,identity):
    # FineRGB: one G4 sample j can affect pixels [4j-9,4j+12] on each axis.
    # Never replace a feature whose output support touches a tracked silhouette.
    actors = ((identity>0)&(identity<1024))[:,None]
    overlap = F.max_pool2d(actors.float(),22,4,9)
    return fraction.masked_fill(overlap>0,0)


class FrozenPair:
    """Two independent causal histories, one strict checkpoint and one sensor read."""
    def __init__(self,cfg,weights):
        self.rec = Recorder(load(FineGenerator,cfg,weights))
        self.empty = load(NullGenerator,cfg,weights)
        self.primary = self.secondary = None

    def step(self,x,src,sr):
        v,self.primary = record(self.rec,x,self.primary,src,sr)
        n,self.secondary = null_features(self.empty,x,v,self.secondary,src,sr)
        fraction = background_fraction(x[1],x[4])
        mixed = route(v["G4"],n["G4"],fraction)
        safe = route(v["G4"],n["G4"],protect(fraction,x[4]))
        with torch.autocast("cuda",torch.bfloat16):
            out = self.rec.net.rgb(mixed).float().sigmoid()
            guarded = self.rec.net.rgb(safe).float().sigmoid()
        actor = ((x[4]>0)&(x[4]<1024))[:,None]
        assert not ((guarded!=v["H2"])&actor).any()
        return dict(motion=v["H2"],surface=out,guarded=guarded)


@torch.inference_mode()
def run(out,views,mode="clean"):
    cfg,weights,info = setup(out,views)
    info["source"].update(module_hashes(FineGenerator))
    for name in ("corr32","corr32_spread","corr32_pair"):
        p = Path("white/diagnostics")/(name+".py")
        info["source"][str(p)] = digest(p)
    info.update(entry="fine_recall.FineGenerator",variant="motion",variants=["motion","surface","guarded"])
    paths = [("",0,"clean")]
    if mode=="full":
        assert info["spec"]["name"]==CLIP
        paths += [(prefix+str(i),i,kind) for kind,prefix in (("body","car"),("ring","ring")) for i in (2,3)]
    else:
        assert mode=="clean"
    frames = [dict(ns=stamp,png={}) for _,stamp in info["spec"]["times"]]
    for prefix,actor,kind in paths:
        pair = FrozenPair(cfg,weights)
        for start,x,src,sr in windows(cfg,info):
            inputs = alter(x,src,actor,kind) if actor else x
            result = pair.step(inputs,src,sr)
            for key,image in result.items():
                for i,im in enumerate(pixels(image)):
                    t = start+i
                    frames[t]["png"][prefix+key] = save(out,prefix+key,t,im)
            if not actor:
                net = pair.rec.net
                for i,row in enumerate(sr):
                    t = start+i
                    assert row["ns"]==frames[t]["ns"]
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
