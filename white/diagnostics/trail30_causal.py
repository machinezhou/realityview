"""Verify the replay prefix when the end of its last input batch is replaced."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from bearing_recall import ContactGenerator
from collect24 import digest, read, write
from diagnostics.trail30 import VIEWS, load, pixels, setup, windows


@torch.inference_mode()
def run(out,root):
    cfg,weights,receipt = setup(out,VIEWS)
    ref = read(root/"audit.json")
    assert all(ref[key]==receipt[key] for key in ("sources","weights","spec"))
    assert all(digest(Path(p))==sha for p,sha in ref["source"].items())
    net = load(ContactGenerator,cfg,weights)
    state = None
    for start,x,source,sr in windows(cfg,receipt):
        # Keep the complete history. Replace future camera data, including
        # first hits, inside the same four-frame vectorized observe() call.
        if start==84:
            x[0][2:].zero_()
            source[2:].zero_()
        with torch.autocast("cuda",torch.bfloat16):
            rgb,_,state,_,_ = net(x,state,source=source,snapshots=sr)
        for i,im in enumerate(pixels(rgb)):
            t = start+i
            path = root/"contact"/f"{t:03}.png"
            assert digest(path)==ref["frames"][t]["png"]["contact"]
            same = np.array_equal(im,cv2.imread(str(path))[:,:,::-1])
            assert same==(t<=85),t
        if start==84:
            break
    write(out/"causal.json",dict(source=digest(Path(__file__)),audit=digest(root/"audit.json"),
          prefix_equal=86,changed=[86,87],peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
