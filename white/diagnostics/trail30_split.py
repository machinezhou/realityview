"""Localize E1 leakage to actor grids vs other grids. Same E5 as the reference."""
from pathlib import Path
import sys

import numpy as np
import torch

from collect24 import digest, write
from diagnostics.layer_readout import Recorder
from diagnostics.occlusion29 import run_recorded
from diagnostics.trail30 import VIEWS, archive, load, minimal, patch, pixels, setup, windows
from source_visibility import VisibleGenerator, first_surface


@torch.inference_mode()
def run(out):
    cfg,weights,receipt = setup(out,VIEWS)
    receipt["source"][str(Path(__file__))] = digest(Path(__file__))
    net = load(VisibleGenerator,cfg,weights)
    rec = Recorder(net)
    rows = []
    state = None
    for start,x,source,sr in windows(cfg,receipt):
        data,state = run_recorded(rec,x,state,source)
        w = data["weights"].reshape(4,4,4,90,160)
        _,owner = first_surface(source,data["coarseGrid"])
        base = minimal(data)
        rec.data = {}
        del data
        clean = pixels(base["H2"])
        for i,im in enumerate(clean):
            assert np.array_equal(im,archive(start+i,1))
            rows.append({})
        for actor,box in ((2,(455,175,550,225)),(3,(920,410,1060,504))):
            l,t,r,b = box
            y,xs = torch.meshgrid(torch.arange(4,720,8,device="cuda"),
                                  torch.arange(4,1280,8,device="cuda"),indexing="ij")
            roi = (xs>=l)&(xs<r)&(y>=t)&(y<b)
            ref = clean[:,t:b,l:r].astype("i2")
            changed,_ = run_recorded(rec,patch(x,source,actor),None,source)
            altered = changed["E1"]
            rec.data = {}
            del changed
            ids,z = x[4][:,4::8,4::8],x[1][:,4::8,4::8]
            for key,where in (("body",ids==actor),("other",(ids!=actor)&(z>0)),
                              ("unknown",z<=0),("local",roi[None]),("all",ids>=0)):
                coarse = base["E3"].clone()
                coarse[:,:48] = torch.where(where[:,None],altered,base["E1"])
                stream = iter(base["E5"].split(1))
                net.warp_history = lambda *args: next(stream)
                net.observe = lambda *args: (coarse,base["D6"])
                try:
                    with torch.autocast("cuda",torch.bfloat16):
                        rgb = net(x,torch.zeros_like(state),source=source)[0]
                    change = np.abs(pixels(rgb)[:,t:b,l:r]-ref).mean((1,2,3))
                    for i,v in enumerate(change):
                        rows[start+i].setdefault(str(actor),{})[key] = float(v)
                finally:
                    del net.observe,net.warp_history
            for i in range(4):
                rows[start+i][str(actor)].update(n=int(roi.sum()),unmapped=int((roi&(z[i]<=0)).sum()),
                    hit=((owner[i]==actor)*w[i])[:,:,roi].sum(-1).tolist(),
                    e1=float((altered[i,:,roi]-base["E1"][i,:,roi]).float().abs().mean()))
    write(out/"split.json",dict(**receipt,frames=rows,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    run(Path(sys.argv[1]))
