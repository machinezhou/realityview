"""A one-frame sensor change followed by nine unmodified frames, repeated ten times."""
from pathlib import Path
import sys

import torch

from collect24 import digest,read,write
from diagnostics.corr32_fallback import EvidencePair
from diagnostics.corr32_spread import tracked
from diagnostics.trail30 import load,pixels,save,setup,windows
from volume_visibility import VolumeGenerator


@torch.inference_mode()
def run(out,final):
    ref = read(final/"audit.json")
    cfg,weights,info = setup(out,Path(ref["views"]))
    assert all(ref[k]==info[k] for k in ("spec","sources","weights","seed","config"))
    assert all(digest(Path(p))==sha for p,sha in ref["source"].items())
    info["source"].update(ref["source"])
    info["source"][str(Path(__file__).relative_to(Path.cwd()))] = digest(Path(__file__))
    frames = [dict(ns=ns,png={},pulse=t%10==0) for t,(_,ns) in enumerate(info["spec"]["times"])]
    old = load(VolumeGenerator,cfg,weights)
    previous = None
    pair = EvidencePair(cfg,weights)
    for start,x,src,sr in windows(cfg,info):
        inject = ((torch.arange(len(sr),device=src.device)+start)%10==0)[:,None,None,None]
        mask = inject&tracked(src[:,:,1])
        fish = torch.where(mask[:,:,None],(x[0]+40/127.5).clamp_max(1),x[0])
        inputs = (fish,*x[1:])
        result = pair.step(inputs,src,sr)
        with torch.autocast("cuda",torch.bfloat16):
            result["volume"],_,previous,_,_ = old(inputs,previous,source=src,snapshots=sr)
        for key,pred in result.items():
            for i,im in enumerate(pixels(pred)):
                t = start+i
                assert sr[i]["ns"]==frames[t]["ns"]
                frames[t]["png"][key] = save(out,key,t,im)
    write(out/"audit.json",dict(**info,frames=frames,base=digest(final/"audit.json")))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
