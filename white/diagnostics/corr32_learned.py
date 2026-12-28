"""Does the existing target classifier improve the surface gate? No new weights."""
from pathlib import Path
import sys

import numpy as np
import torch

from collect24 import digest,read,write
from diagnostics.corr32_boundary import BoundaryPair,protect_last
from diagnostics.corr32_pair import background_fraction,route
from diagnostics.corr32_spread import null_features,record,static
from diagnostics.trail30 import pixels,save,setup,windows
from diagnostics.trail30_score import load_frame


@torch.inference_mode()
def run(out,final):
    ref = read(final/"audit.json")
    assert read(final/"execution.json")["exit_code"]==0
    cfg,weights,info = setup(out,Path(ref["views"]))
    assert all(info[k]==ref[k] for k in ("weights","spec","sources","config","seed"))
    assert all(digest(Path(p))==sha for p,sha in ref["source"].items())
    info["source"].update(ref["source"])
    info["source"][str(Path(__file__).relative_to(Path.cwd()))] = digest(Path(__file__))
    pair = BoundaryPair(cfg,weights)
    frames = []
    for start,x,src,sr in windows(cfg,info):
        v,pair.primary = record(pair.rec,x,pair.primary,src,sr)
        n,pair.secondary = null_features(pair.empty,x,v,pair.secondary,src,sr)
        mask = static(x[1],x[4])
        mixed = route(v["G4"],n["G4"],background_fraction(x[1],x[4]))
        with torch.autocast("cuda",torch.bfloat16):
            net = pair.rec.net
            # The existing four-way head is trained on the target, after fusion.
            # Permit background isolation only when SR and this head agree.
            prediction = net.aux(v["G4"])[:,:4].float().argmax(1)
            allowed = mask&(prediction==0)
            output = protect_last(net.rgb,v["G4"],mixed,allowed)
        assert not ((output!=v["H2"])&~allowed[:,None]).any()
        for i,(im,control) in enumerate(zip(pixels(output),pixels(v["H2"]),strict=True)):
            t = start+i
            assert np.array_equal(control,load_frame(final,"verified",t,ref))
            frames.append(dict(ns=sr[i]["ns"],png=dict(learned=save(out,"learned",t,im)),
                               kept=int((mask[i]&~allowed[i]).sum())))
    write(out/"audit.json",dict(**info,frames=frames,variant="learned",base=digest(final/"audit.json")))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
