"""Use measured first surfaces when neither foreground evidence nor a clean alternative exists."""
from pathlib import Path
import gc
import sys

import numpy as np
import torch

from collect24 import digest,read,write
from diagnostics.corr32 import module_hashes,sensor_record
from diagnostics.corr32_boundary import BoundaryPair
from diagnostics.corr32_spread import NullGenerator
from diagnostics.echo31_trace import alter
from diagnostics.layer_readout import Recorder
from diagnostics.trail30 import CLIP,load,pixels,save,setup,windows
from observation_choice import ChoiceGenerator


class EvidencePair(BoundaryPair):
    def __init__(self,cfg,weights):
        self.rec = Recorder(load(ChoiceGenerator,cfg,weights))
        self.empty = load(NullGenerator,cfg,weights)
        self.primary = self.secondary = None


@torch.inference_mode()
def run(out,base,mode="clean"):
    ref = read(base/"audit.json")
    assert read(base/"execution.json")["exit_code"]==0
    assert all(digest(Path(p))==sha for p,sha in ref["source"].items())
    cfg,weights,info = setup(out,Path(ref["views"]))
    assert all(ref[k]==info[k] for k in ("spec","sources","weights","config","seed"))
    info["source"].update(ref["source"])
    info["source"].update(module_hashes(ChoiceGenerator))
    for name in ("corr32_boundary","corr32_fallback"):
        p = Path("white/diagnostics")/(name+".py")
        info["source"][str(p)] = digest(p)
    info.update(variant="verified",variants=["verified","boundary"],entry="observation_choice.ChoiceGenerator",
                base=digest(base/"audit.json"))
    paths = [("",0,"clean")]
    if mode=="full":
        assert info["spec"]["name"]==CLIP
        paths += [(prefix+str(i),i,kind) for kind,prefix in (("body","car"),("ring","ring")) for i in (2,3)]
    else:
        assert mode=="clean"
    frames = [dict(ns=stamp,png={}) for _,stamp in info["spec"]["times"]]
    for prefix,actor,kind in paths:
        pair = EvidencePair(cfg,weights)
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
