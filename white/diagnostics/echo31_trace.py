"""Paired interventions on the frozen 2.10 replay. No labels or target RGB."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from bearing_recall import ContactGenerator
from collect24 import digest, read, write
from diagnostics.layer_readout import Recorder
from diagnostics.trail30 import VIEWS, load, pixels, setup, windows

PREVIOUS = Path("runs/trail30g")


def alter(x,source,actor,mode):
    support = source[:,:,1]==actor
    if mode=="ring":
        # Half the width of the local A4 receptive field. This band can
        # include true background. It is deliberately not a segmentation.
        band = F.max_pool2d(support.float(),19,1,9)>0
        support = band&~support
    elif mode!="body":
        raise ValueError(mode)
    return (torch.where(support[:,:,None],(x[0]+40/127.5).clamp_max(1),x[0]),*x[1:])


def record(rec,x,h,src,sr):
    hook = rec.net.register_forward_pre_hook(
        lambda m,args,kw:(args,dict(kw,source=src,snapshots=sr)),with_kwargs=True)
    try:
        r,h = rec(x,h)
        # E3 is the actual post-recall tensor, E1 from the base sampler is pre-recall.
        return {k:r[k] for k in ("B5","B6","D6","E3","E4","E5","F2","F3","F4","F5","F6","G1","G3","H2")},h
    finally:
        rec.data = {}
        hook.remove()


def merge(lower,skip):
    return torch.cat([F.interpolate(lower,size=skip.shape[-2:],mode="bilinear",align_corners=False),skip],1)


def decode(net,r,*,e3=None,e5=None,d6=None,f3=None,f6=None,g1=None,g3=None):
    if g1 is None:
        if f3 is None:
            e4 = net.fuse(torch.cat([r["B6"],e3],1)) if e3 is not None else r["E4"]
            history = r["E5"] if e5 is None else e5
            states = []
            for cur,prev in zip(e4.split(1),history.split(1),strict=True):
                reset,keep = net.gates(torch.cat([cur,prev],1)).sigmoid().chunk(2,1)
                update = net.update(torch.cat([cur,reset*prev],1)).tanh()
                states.append(keep*prev+(1-keep)*update)
            f3 = torch.cat([e4,torch.cat(states)],1)
        if f6 is None:
            mid = net.middle(f3)
            f6 = net.up16(merge(net.deep(mid),mid))
        g1 = net.up8(merge(f6,f3))
    if g3 is None:
        g3 = net.refine(r["B5"],g1,r["D6"] if d6 is None else d6)
    return net.rgb(net.up4(merge(g1,g3))).float().sigmoid()


def branches(net,r,a,ids,actor):
    v,u = r["E3"],a["E3"]
    assert torch.equal(decode(net,r,e3=v,e5=r["E5"]),r["H2"])
    assert torch.equal(decode(net,r,e3=u,e5=a["E5"],d6=a["D6"]),a["H2"])
    yield "all",a["H2"]
    yield "reset",decode(net,r,e5=torch.zeros_like(r["E5"]))
    yield "E5",decode(net,r,e5=a["E5"])
    yield "D6",decode(net,r,d6=a["D6"])
    yield "E1",decode(net,r,e3=torch.cat([u[:,:48],v[:,48:]],1))
    yield "E2",decode(net,r,e3=torch.cat([v[:,:48],u[:,48:96],v[:,96:]],1))
    yield "mass",decode(net,r,e3=torch.cat([v[:,:96],u[:,96:]],1))
    yield "allObs",decode(net,r,e3=u,d6=a["D6"])
    own = ids[:,None,4::8,4::8]==actor
    for key,area in (("inside",own),("outside",~own)):
        yield "E1"+key,decode(net,r,e3=torch.cat([torch.where(area,u[:,:48],v[:,:48]),v[:,48:]],1))
        yield "F3"+key,decode(net,r,f3=torch.where(area,a["F3"],r["F3"]))
        yield "G1"+key,decode(net,r,g1=torch.where(area,a["G1"],r["G1"]))
    yield "E4skip",decode(net,r,f3=torch.cat([a["E4"],r["F2"]],1),f6=r["F6"])
    yield "F2skip",decode(net,r,f3=torch.cat([r["E4"],a["F2"]],1),f6=r["F6"])
    yield "deep",decode(net,r,f3=r["F3"],f6=net.up16(merge(a["F5"],r["F4"])))
    yield "middle",decode(net,r,f3=r["F3"],f6=net.up16(merge(r["F5"],a["F4"])))
    yield "F6",decode(net,r,f3=r["F3"],f6=a["F6"])
    yield "G1",decode(net,r,g1=a["G1"],g3=r["G3"])
    yield "G3",decode(net,r,g1=r["G1"],g3=a["G3"])


@torch.inference_mode()
def run(out,actor,mode):
    cfg,weights,info = setup(out,VIEWS)
    ref = read(PREVIOUS/"audit.json")
    assert ref["spec"]==info["spec"] and ref["weights"]==info["weights"]
    assert all(digest(Path(p))==h for p,h in ref["source"].items())
    clean,changed = [Recorder(load(ContactGenerator,cfg,weights)) for _ in range(2)]
    h = ha = None
    frames = []
    for start,x,src,sr in windows(cfg,info):
        r,h = record(clean,x,h,src,sr)
        a,ha = record(changed,alter(x,src,actor,mode),ha,src,sr)
        for i,im in enumerate(pixels(r["H2"])):
            t = start+i
            p = PREVIOUS/"contact"/f"{t:03}.png"
            assert digest(p)==ref["frames"][t]["png"]["contact"]
            assert np.array_equal(im,cv2.imread(str(p))[:,:,::-1])
        base = (r["H2"]*255).round().short()
        changes = {}
        with torch.autocast("cuda",torch.bfloat16):
            for key,im in branches(clean.net,r,a,x[4],actor):
                changes[key] = ((im*255).round().short()-base).abs().sum(1,dtype=torch.short)
                if key in ("reset","all"):
                    from diagnostics.trail30 import save
                    for i,pic in enumerate(pixels(im)):
                        save(out,key,start+i,pic)
        arr = torch.stack(list(changes.values()),1).cpu().numpy()
        for i,frame in enumerate(arr):
            p = out/f"{start+i:03}.npy"
            np.save(p,frame)
            frames.append(digest(p))
        changes_keys = list(changes)
        del arr,r,a,changes
    write(out/"trace.json",dict(source=digest(Path(__file__)),baseline=digest(PREVIOUS/"audit.json"),
          keys=changes_keys,actor=actor,mode=mode,frames=frames,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
