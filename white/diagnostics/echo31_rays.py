"""Map positive detail taps back to raw camera coordinates near a silhouette."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from bearing_recall import ContactGenerator
from collect24 import digest, read, write
from diagnostics.echo31 import module_hashes
from diagnostics.echo31_trace import PREVIOUS
from diagnostics.layer_readout import Recorder
from diagnostics.trail30 import VIEWS, load, pixels, setup, windows
from source_visibility import first_surface
from temporal import Surround


def inspect(data,inputs,source,net):
    z = inputs[1][:,None,2::4,2::4]
    ids = inputs[4][:,None,2::4,2::4]
    uv,_ = Surround.project_depth(net.surround,z,net.fine_rays)
    shift = data["fineGrid"][:,:,None]
    d0,i0 = first_surface(source,uv)
    d1,i1 = first_surface(source,shift)
    rays = z*net.fine_rays+z.new_tensor([-8.,0.,6.])[:,None,None]
    centres = net.surround.rig[:,:3]*z.new_tensor([1.,-1.,1.])
    radius = torch.linalg.vector_norm(rays[:,None]-centres[None,:,:,None,None],dim=2)
    measured = (i0[:,:,0]==ids)&(i1[:,:,0]==ids)&(d0[:,:,0]>0)&(d1[:,:,0]>0)
    weight = data["mass"]
    out = []
    for actor in (2,3):
        support = source[:,:,1]==actor
        ring = (F.max_pool2d(support.float(),19,1,9)>0)&~support
        mask = F.grid_sample(ring.flatten(0,1).float()[:,None],data["fineGrid"].flatten(0,1),
                             mode="nearest",align_corners=False).reshape_as(weight)>0
        valid = (ids>=1024)&(weight>0)&mask
        b,c,y,x = torch.where(valid)
        coords = (data["fineGrid"][b,c,y,x]+1)*320
        out.append(torch.stack([b,torch.full_like(b,actor),c,4*x+2,4*y+2,*coords.T,
                                ids[b,0,y,x],measured[valid],weight[valid],data["G2"][b,0,y,x],
                                radius[valid],d1[:,:,0][valid]],1))
    return torch.cat(out).cpu().numpy()


@torch.inference_mode()
def run(out):
    cfg,weights,info = setup(out,VIEWS)
    ref = read(PREVIOUS/"audit.json")
    assert ref["spec"]==info["spec"]
    net = load(ContactGenerator,cfg,weights)
    rec = Recorder(net)
    # Retain only the geometry of the actual D4 selection in addition to H2.
    observations = []
    h = None
    for start,x,src,sr in windows(cfg,info):
        hook = net.register_forward_pre_hook(lambda m,a,kw:(a,dict(kw,source=src,snapshots=sr)),with_kwargs=True)
        try:
            data,h = rec(x,h)
            values = inspect(data,x,src,net)
            values[:,0] += start
            observations.append(values)
            for i,im in enumerate(pixels(data["H2"])):
                t = start+i
                p = PREVIOUS/"contact"/f"{t:03}.png"
                assert digest(p)==ref["frames"][t]["png"]["contact"]
                assert np.array_equal(im,cv2.imread(str(p))[:,:,::-1])
        finally:
            hook.remove()
            rec.data = {}
        del data
    p = out/"rays.npy"
    np.save(p,np.vstack(observations))
    write(out/"rays.json",dict(source=module_hashes(ContactGenerator),baseline=digest(PREVIOUS/"audit.json"),
          rays=digest(p),columns="t actor lens x y u v key both mass gate expected measured".split()))


if __name__=="__main__":
    run(Path(sys.argv[1]))
