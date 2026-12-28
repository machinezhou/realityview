"""Metamorphic replays: frame-local index changes and corrupted future inputs."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from collect24 import digest, read, write
from diagnostics.trail30 import VIEWS, load, pixels, setup, windows
from volume_visibility import VolumeGenerator


def reorder(x,source,sr):
    k = x[4].clone()
    src = source.clone()
    records = []
    # ID 1 carries ego-specific lamps. Reverse all other frame-local indices
    # every other exposure, with object poses and source geometry kept paired.
    for i,frame in enumerate(sr):
        actors = frame["actors"]
        if i%2:
            for ids in (k[i],src[i,:,1]):
                moving = (ids>1)&(ids<=len(actors))
                ids[moving] = len(actors)+2-ids[moving]
            actors = actors[:1]+actors[:0:-1]
        records.append(dict(frame,actors=actors))
    return (*x[:4],k,*x[5:]),src,records


@torch.inference_mode()
def check_replay(out,final):
    cfg,weights,info = setup(out,VIEWS)
    audit = read(final/"audit.json")
    assert all(audit[k]==info[k] for k in ("spec","sources","weights"))
    assert all(digest(Path(p))==sha for p,sha in audit["source"].items())
    result = {}
    for mode in ("permutation","future"):
        net = load(VolumeGenerator,cfg,weights)
        state = None
        changed = []
        for start,x,source,sr in windows(cfg,info):
            if mode=="permutation":
                x,source,sr = reorder(x,source,sr)
            elif start==84:
                x[0][2:].zero_()
                source[2:].zero_()
            with torch.autocast("cuda",torch.bfloat16):
                pred,_,state,_,_ = net(x,state,source=source,snapshots=sr)
            for i,im in enumerate(pixels(pred)):
                t = start+i
                p = final/"volume"/f"{t:03}.png"
                assert digest(p)==audit["frames"][t]["png"]["volume"]
                if not np.array_equal(im,cv2.imread(str(p))[:,:,::-1]):
                    changed.append(t)
            if mode=="future" and start==84:
                break
        result[mode] = dict(compared=t+1,changed=changed)
        del net
    write(out/"verify.json",dict(source=digest(Path(__file__)),audit=digest(final/"audit.json"),results=result))
    assert result["future"]["changed"]==[86,87] and not result["permutation"]["changed"],result


if __name__=="__main__":
    check_replay(*map(Path,sys.argv[1:]))
