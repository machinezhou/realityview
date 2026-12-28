"""Replay all three independent readouts with paired ID changes or unseen inputs."""
from pathlib import Path
import gc
import sys

import numpy as np
import torch

from collect24 import digest,read,write
from diagnostics.corr32_pair import FrozenPair
from diagnostics.corr32_boundary import BoundaryPair
from diagnostics.corr32_fallback import EvidencePair
from diagnostics.echo31_verify import reorder
from diagnostics.trail30 import pixels,setup,windows
from diagnostics.trail30_score import load_frame


@torch.inference_mode()
def check(out,final):
    audit = read(final/"audit.json")
    cfg,weights,info = setup(out,Path(audit["views"]))
    assert all(audit[k]==info[k] for k in ("spec","sources","weights","config","seed"))
    assert all(digest(Path(p))==sha for p,sha in audit["source"].items())
    result = {}
    for mode in ("permutation","future"):
        variants = audit.get("variants",[audit["variant"]])
        replay = FrozenPair
        if "boundary" in variants:
            replay = EvidencePair if audit["entry"]=="observation_choice.ChoiceGenerator" else BoundaryPair
        pair = replay(cfg,weights)
        changed = {k:[] for k in variants}
        for start,x,source,sr in windows(cfg,info):
            if mode=="permutation":
                x,source,sr = reorder(x,source,sr)
            elif start==84:
                x[0][2:].zero_()
                source[2:].zero_()
            for key,pred in pair.step(x,source,sr).items():
                if key not in changed:
                    continue
                for i,im in enumerate(pixels(pred)):
                    t = start+i
                    if not np.array_equal(im,load_frame(final,key,t,audit)):
                        changed[key].append(t)
            if mode=="future" and start==84:
                break
        result[mode] = dict(compared=t+1,changed=changed)
        del pair
        gc.collect()
    write(out/"verify.json",dict(source=digest(Path(__file__)),audit=digest(final/"audit.json"),results=result))
    assert all(c==[86,87] for c in result["future"]["changed"].values()),result
    assert not any(result["permutation"]["changed"].values()),result


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
