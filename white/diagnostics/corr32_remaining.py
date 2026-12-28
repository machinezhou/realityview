"""Identify the depth ordering of each remaining D4 centre from the locked probe."""
from pathlib import Path
import sys

import numpy as np
import torch

from collect24 import digest,read,write
from diagnostics.corr32_lock import sparse
from diagnostics.echo31_score import check
from diagnostics.layer_readout import Recorder
from diagnostics.trail30 import load,pixels,setup,windows
from diagnostics.trail30_score import load_frame
from observation_choice import ChoiceGenerator
from source_visibility import first_surface
from volume_visibility import source_rays,volumes


@torch.inference_mode()
def check_centres(out,base,final,lock):
    a,b,r = [read(p/"audit.json") for p in (base,final,lock)]
    assert b["entry"]=="observation_choice.ChoiceGenerator"
    assert r["clean"][-1]==digest(final/"audit.json") and b["base"]==digest(base/"audit.json")
    assert all(digest(Path(p))==sha for p,sha in b["source"].items())
    cfg,weights,info = setup(out,Path(b["views"]))
    assert all(b[k]==info[k] for k in ("weights","spec","config","sources","seed"))
    net = load(ChoiceGenerator,cfg,weights)
    rec = Recorder(net)
    state = None
    rows = []
    rig = net.surround.rig
    rays,disk = source_rays(rig,640)
    for start,x,src,sr in windows(cfg,info):
        hook = net.register_forward_pre_hook(lambda m,args,kw:(args,dict(kw,source=src,snapshots=sr)),with_kwargs=True)
        try:
            v,state = rec(x,state)
        finally:
            hook.remove()
        uv = v["fineGrid"][:,:,None]
        marked = torch.zeros_like(src)
        for i,frame in enumerate(sr):
            pos,use = sparse(base,a,start+i)
            c,y,xs = pos[:,use]
            bound = volumes(frame,rig,rays,disk)
            marked[i,c,:,y,xs] = bound[c,:,y,xs]
        far,_ = first_surface(marked,uv)
        far = far[:,:,0]
        d = x[1][:,None,2::4,2::4]
        k = x[4][:,None,2::4,2::4]
        xyz = net.fine_rays*d+d.new_tensor([-8,0,6])[:,None,None]
        origin = rig[:,:3]*d.new_tensor([1.,-1.,1.])
        dist = torch.linalg.vector_norm(xyz[:,None]-origin[None,:,:,None,None],dim=2)
        hits = (far>0)&(v["mass"]>0)&(d>0)&((k==0)|(k>=1024))
        margin = dist-far
        conflict = hits&(margin>(dist*.03).clamp_min(.15))
        for i,image in enumerate(pixels(v["H2"])):
            t = start+i
            assert np.array_equal(image,load_frame(final,"verified",t,b))
            path = check(lock/f"boundary{t:03}.npy",r["frames"][t]["reads"]["boundary"])
            assert np.array_equal(hits[i].sum(0).cpu().numpy(),np.load(path)[0])
            rows.append(dict(t=t,hits=int(hits[i].sum()),closer=int((hits[i]&(margin[i]<=0)).sum()),
                             violation=int(conflict[i].sum())))
        rec.data = {}
    totals = {k:sum(r[k] for r in rows) for k in ("hits","closer","violation")}
    print(totals)
    write(out/"result.json",dict(source=digest(Path(__file__)),base=digest(lock/"audit.json"),rows=rows,totals=totals))
    assert totals["violation"]==0


if __name__=="__main__":
    check_centres(*map(Path,sys.argv[1:]))
